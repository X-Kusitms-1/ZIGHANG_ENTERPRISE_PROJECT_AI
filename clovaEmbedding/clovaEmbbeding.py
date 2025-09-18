import argparse
import json
import glob
import uuid
import time
import random
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import requests
from tqdm import tqdm

# ===== 고정값 =====
BASE_URL   = "https://clovastudio.stream.ntruss.com"
ENDPOINT   = "/v1/api-tools/embedding/v2"                 # 변경 금지
API_KEY    = "nv---"    # Bearer 키

TIMEOUT_S  = 60
NORMALIZE  = True
OVERLAP_CHARS = 200   # 분할 시 경계 완화용(문자 단위)
SAFETY_CHARS  = 64    # 바이너리서치 최대값에서 약간 덜 보내기

# 레이트 리미트
TARGET_RPS        = 1.2        # 초당 0.5건 (2초/건)
MIN_INTERVAL_S    = 1.0 / TARGET_RPS
MAX_INTERVAL_S    = 10.0
SUCCESS_RELAX_N   = 8
JITTER_S          = 0.3
RETRY_429_MAX     = 8
RETRY_5XX_MAX     = 3

IN_DIR  = Path("./llm_json_output_fraction")
OUT_DIR = Path("./embedding/output")
CANDIDATE_TEXT_KEYS = ["text", "content", "body", "ocr_text", "description", "message"]
URL = f"{BASE_URL.rstrip('/')}{ENDPOINT}"

logger = logging.getLogger("clovaEmbedding")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

# ---------- 레이트 리미터 ----------
class AdaptiveRateLimiter:
    def __init__(self, init_interval: float, max_interval: float):
        self.interval = max(init_interval, 0.0)
        self.base_interval = self.interval
        self.max_interval = max_interval
        self.last_ts = 0.0
        self.success_streak = 0

    def wait(self):
        now = time.monotonic()
        due = self.last_ts + self.interval
        if due > now:
            time.sleep(due - now + random.uniform(0, JITTER_S))

    def mark(self):
        self.last_ts = time.monotonic()

    def on_success(self):
        self.mark()
        self.success_streak += 1
        if self.success_streak >= SUCCESS_RELAX_N and self.interval > self.base_interval:
            self.interval = max(self.base_interval, self.interval * 0.95)
            self.success_streak = 0

    def on_429(self, retry_after: Optional[float] = None):
        self.mark()
        self.success_streak = 0
        if retry_after is not None:
            sleep_s = float(retry_after) + random.uniform(0, JITTER_S)
            logger.warning(f"429 Retry-After={retry_after}s → sleep {sleep_s:.2f}s")
            time.sleep(sleep_s)
            self.interval = min(self.max_interval, max(self.interval * 1.25, retry_after))
        else:
            self.interval = min(self.max_interval, max(self.interval * 1.5, self.base_interval * 1.5))
            logger.warning(f"429 → increase interval to {self.interval:.2f}s")
            time.sleep(self.interval + random.uniform(0, JITTER_S))

    def on_other_backoff(self, attempt: int, base: float = 1.5):
        self.mark()
        sleep_s = (base ** attempt) + random.uniform(0, JITTER_S)
        logger.warning(f"Server/backoff attempt {attempt} → sleep {sleep_s:.2f}s")
        time.sleep(sleep_s)

limiter = AdaptiveRateLimiter(MIN_INTERVAL_S, MAX_INTERVAL_S)

# ---------- 예외 ----------
class TokenLimitError(Exception):
    pass

# ---------- 응답 처리 ----------
def _extract_vector(resp: Dict[str, Any]) -> Optional[List[float]]:
    """
    CLOVA Studio API Tools 응답 공통 파서
    - 임베딩: {"status": {...}, "result": {"embedding": [...], "inputTokens": N}}
    - (참고) jobReasoning: {"status": {...}, "result": {"jobReasoning": [...]} }
    """
    if not isinstance(resp, dict):
        return None

    # 1) 최상위 바로 벡터가 오는 경우(방어적)
    for k in ("embedding", "jobReasoning"):
        if k in resp and isinstance(resp[k], list):
            return resp[k]

    # 2) result 하위
    result = resp.get("result")
    if isinstance(result, dict):
        for k in ("embedding", "jobReasoning", "vector", "data"):
            v = result.get(k)
            if isinstance(v, list):
                return v

    return None

def _looks_like_token_error(status: int, body: str) -> bool:
    body_l = (body or "").lower()
    return status in (400, 413) and any(
        kw in body_l for kw in ["token", "length", "too long", "exceed", "maximum", "max", "too many"]
    )

def _normalize(v: np.ndarray) -> np.ndarray:
    if not NORMALIZE: return v
    n = float(np.linalg.norm(v))
    return v if n == 0 else v / n

# ---------- I/O ----------
def load_text(path: Path) -> str:
    if path.suffix.lower() == ".json":
        with path.open("r", encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, dict):
            for k in CANDIDATE_TEXT_KEYS:
                if k in obj and isinstance(obj[k], str):
                    return obj[k]
            strings = [str(v) for v in obj.values() if isinstance(v, str)]
            if strings:
                return "\n".join(strings)
        return json.dumps(obj, ensure_ascii=False)
    else:
        with path.open("r", encoding="utf-8") as f:
            return f.read()

def already_embedded(out_path: Path, verify: bool = True) -> bool:
    """결과가 이미 있고 유효하면 True"""
    if not out_path.exists(): return False
    if not verify: return True
    try:
        arr = np.load(out_path, mmap_mode="r")
        return arr.ndim == 1 and arr.size > 0 and np.isfinite(arr[:10]).all()
    except Exception:
        return False

# ---------- API ----------
def request_embed(text: str) -> np.ndarray:
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "X-NCP-CLOVASTUDIO-REQUEST-ID": str(uuid.uuid4()),
    }
    payload = {"text": text}

    attempt_429 = 0
    attempt_5xx = 0

    while True:
        limiter.wait()
        try:
            resp = requests.post(URL, headers=headers, json=payload, timeout=TIMEOUT_S)
        except requests.RequestException:
            attempt_5xx += 1
            if attempt_5xx <= RETRY_5XX_MAX:
                limiter.on_other_backoff(attempt_5xx)
                continue
            raise

        if resp.status_code == 200:
            limiter.on_success()
            data = resp.json()
            vec = _extract_vector(data)
            if vec is None:
                raise RuntimeError(f"Unexpected response: {data}")
            return _normalize(np.asarray(vec, dtype=np.float32))

        if resp.status_code == 429:
            attempt_429 += 1
            retry_after = None
            try:
                ra = resp.headers.get("Retry-After")
                if ra: retry_after = float(ra.strip())
            except Exception:
                retry_after = None
            limiter.on_429(retry_after)
            if attempt_429 <= RETRY_429_MAX:
                continue
            raise RuntimeError(f"Too many 429s: {resp.text}")

        if _looks_like_token_error(resp.status_code, resp.text):
            raise TokenLimitError(resp.text)

        if resp.status_code in (500, 502, 503, 504):
            attempt_5xx += 1
            if attempt_5xx <= RETRY_5XX_MAX:
                limiter.on_other_backoff(attempt_5xx)
                continue

        raise RuntimeError(f"API error {resp.status_code}: {resp.text}")

# ---------- 길이 초과 시만 분할 ----------
def discover_max_chars(text: str) -> Tuple[int, np.ndarray]:
    low, high = 1, len(text)
    best_len, best_vec = 0, None
    while low <= high:
        mid = (low + high) // 2
        try:
            vec = request_embed(text[:mid])
            best_len, best_vec = mid, vec
            low = mid + 1
        except TokenLimitError:
            high = mid - 1
    if best_len <= 0: raise RuntimeError("텍스트가 너무 길어 한 글자도 보낼 수 없습니다.")
    return best_len, best_vec  # best_vec는 미사용이지만 남겨둠

def split_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    res, n, i = [], len(text), 0
    while i < n:
        j = min(i + chunk_size, n)
        cut = text[i:j]
        if "\n" in cut and j < n:
            last_nl = cut.rfind("\n")
            if last_nl > 0 and (j - (i + last_nl)) <= 400:
                j = i + last_nl
                cut = text[i:j]
        res.append(cut)
        if j == n: break
        i = max(j - overlap, i + 1)
    return res

def embed_auto(text: str) -> np.ndarray:
    try:
        return request_embed(text)
    except TokenLimitError:
        max_len, _ = discover_max_chars(text)
        safe_len = max(1, max_len - SAFETY_CHARS)
        chunks = split_text(text, chunk_size=safe_len, overlap=OVERLAP_CHARS)
        mat = np.vstack([request_embed(c) for c in chunks])
        return _normalize(mat.mean(axis=0))

# ---------- 메인 ----------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="기존 결과가 있어도 덮어쓰기")
    parser.add_argument("--no-verify", action="store_true", help="존재 여부만 보고 스킵(로딩 검증 생략)")
    parser.add_argument("--pattern", default="*.*", help="입력 글롭 패턴 (기본 '*.*')")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(str(IN_DIR / args.pattern)))
    if not files:
        logger.warning(f"No input files in {IN_DIR} (pattern={args.pattern})")
        return

    done = skipped = failed = 0

    for fp in tqdm(files, desc="Clova Embedding", unit="file"):
        p = Path(fp)
        out_path = OUT_DIR / f"{p.stem}.npy"

        # 이미 결과 있으면 스킵
        if not args.force and already_embedded(out_path, verify=not args.no_verify):
            skipped += 1
            continue

        try:
            text = load_text(p).strip()
            if not text:
                logger.warning(f"Empty text: {p.name}, skip")
                skipped += 1
                continue
            vec = embed_auto(text)
            np.save(out_path, vec)
            done += 1
        except Exception as e:
            logger.error(f"Failed: {p.name} -> {e}")
            failed += 1

    print(f"\nSummary: done={done}, skipped={skipped}, failed={failed}, total={len(files)}")

    # 간단 검증
    try:
        existing = sorted(glob.glob(str(OUT_DIR / "*.npy")))
        if len(existing) >= 2:
            v1 = np.load(existing[0]); v2 = np.load(existing[1])
            print("cosine(v1, v2) =", float(np.dot(v1, v2)))
    except Exception:
        pass

if __name__ == "__main__":
    main()
