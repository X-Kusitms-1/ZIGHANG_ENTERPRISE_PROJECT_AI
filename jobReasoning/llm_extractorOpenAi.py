from __future__ import annotations
import json, time, random, threading
from typing import Optional, Dict, Any
from pathlib import Path
from openai import OpenAI  # OpenAI 직통 SDK

# ===== 하드코딩 설정 =====
OPENAI_API_KEY = "-"   # ← 여기에 실제 OpenAI 키
MODEL          = "gpt-5-nano"      # ← 필요 시 다른 모델명

# ===== 디버그 출력 경로 =====
DEBUG_DIR = Path(__file__).resolve().parent / "output" / "_debug"
DEBUG_DIR.mkdir(parents=True, exist_ok=True)

# ===== 전역 레이트 리미터 (토큰 버킷) =====
class _GlobalRateLimiter:
    def __init__(self, rps: float = 2.0, burst: int = 4):
        self.rps = max(0.1, float(rps))
        self.capacity = max(1, int(burst))
        self.tokens = float(self.capacity)
        self.lock = threading.Lock()
        self.last = time.monotonic()

    def configure(self, rps: float, burst: int):
        with self.lock:
            self.rps = max(0.1, float(rps))
            self.capacity = max(1, int(burst))
            self.tokens = min(self.tokens, float(self.capacity))
            self.last = time.monotonic()

    def acquire(self):
        while True:
            with self.lock:
                now = time.monotonic()
                elapsed = now - self.last
                # 토큰 리필
                self.tokens = min(self.capacity, self.tokens + elapsed * self.rps)
                if self.tokens >= 1.0:
                    self.tokens -= 1.0
                    self.last = now
                    return
                # 기다릴 시간 계산
                need = 1.0 - self.tokens
                wait = need / self.rps
                self.last = now
            time.sleep(min(wait, 0.5))

_GLOBAL_RL = _GlobalRateLimiter(rps=2.0, burst=4)

def configure_rate_limiter(*, rps: float, burst: int):
    _GLOBAL_RL.configure(rps, burst)

def _dump_debug(stem: str, *, raw: str = "", prompt: str = "", reason: str = ""):
    (DEBUG_DIR / f"{stem}.raw.txt").write_text(raw or "", encoding="utf-8")
    (DEBUG_DIR / f"{stem}.prompt.txt").write_text(prompt or "", encoding="utf-8")
    (DEBUG_DIR / f"{stem}.why.txt").write_text(reason or "", encoding="utf-8")

def _clip_text(s: str, max_chars: int) -> str:
    s = (s or "").strip()
    if len(s) <= max_chars:
        return s
    half = max_chars // 2
    head = s[:half]
    tail = s[-half:]
    return head + "\n\n[...중략...]\n\n" + tail

# ──────────────────────────────────────────────────────────────────────────────
# 프롬프트: inferred.*는 "문장 배열"을 강제(키워드/명사 나열 금지)
# ──────────────────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """
너는 채용공고에서 구조화 정보를 추출하는 분석가다.

규칙:
- 원문에 명시된 정보는 해당 필드에 그대로 채운다.
- 명시가 부족한 항목은 inferred 섹션에서 합리적으로 추론하여 채운다.
- inferred.*의 리스트 항목은 키워드가 아닌 '완전한 서술형 한 문장'으로 작성하고, 마침표로 끝낸다.
  (예: "안전" X → "안전 규정을 철저히 준수합니다." O)
- 근거가 부족하면 요약은 간결히, confidence는 낮게 설정한다.
- 유효한 JSON 하나만 출력(설명/주석/코드블록 금지).
- skills는 소문자/하이픈 기준 정규화 토큰(예: 'spring-boot','mysql','redis','kubernetes','aws').
- 경력연차: '2년 이상'→ min=2, max=null / '신입'→ min=0, max=0.
- 학력수준: HS|BA|BS|MS|PhD|NONE|ANY (불명확하면 ANY).
- career_level: INTERN|JUNIOR|MID|SENIOR|LEAD|ANY (불명확하면 ANY).
- ⚠️ 모든 출력은 반드시 한국어로만 작성하라. 영어 단어, 영어 토큰, 번역되지 않은 표현은 허용되지 않는다.
"""

SCHEMA_HINT = {
  "type": "object",
  "properties": {
    "title": {"type": ["string","null"]},
    "company": {"type": ["string","null"]},
    "experience": {
      "type": "object",
      "properties": {
        "min_years": {"type": ["integer","null"]},
        "max_years": {"type": ["integer","null"]},
        "career_level": {"type": ["string","null"]}
      }
    },
    "skills": {"type": "array", "items": {"type": "string"}},
    "location": {"type": ["string","null"]},
    "education_level": {"type": ["string","null"]},
    "qualifications": {"type": "array", "items": {"type": "string"}},
    "inferred": {
      "type": "object",
      "properties": {
        "required_competencies": {
          "type": "object",
          "properties": {
            "points": {"type": "array", "items": {"type": "string"}}
          }
        },
        "talent_profile": {
          "type": "object",
          "properties": {
            "traits": {"type": "array", "items": {"type": "string"}}
          }
        },
        "culture": {
          "type": "object",
          "properties": {
            "keywords": {"type": "array", "items": {"type": "string"}}
          }
        }
      }
    }
  },
  "required": [
    "title","company","experience","skills","location",
    "education_level","qualifications","inferred"
  ]
}

def build_user_prompt(job_text: str,
                      job_title: Optional[str] = None,
                      company: Optional[str] = None,
                      job_url: Optional[str] = None,
                      published_at: Optional[str] = None) -> str:
    return f"""
다음 채용공고 원문을 읽고 지정 스키마에 맞춰 JSON만 출력하라.

중요:
- inferred.required_competencies.points / inferred.talent_profile.traits / inferred.culture.keywords
  의 각 요소는 키워드가 아닌 **한 문장**으로 작성하고 **반드시 마침표로 끝낼 것**.

[입력 메타]
title: {job_title or ""}
company: {company or ""}
url: {job_url or ""}
published_at: {published_at or ""}

[출력 JSON 스키마]ㅇㅑㄴ

{json.dumps(SCHEMA_HINT, ensure_ascii=False, indent=2)}

[원문]
{job_text}
""".strip()

def _safe_json_parse(s: str) -> Dict[str, Any]:
    try:
        return json.loads(s)
    except Exception:
        i, j = s.find("{"), s.rfind("}")
        if 0 <= i < j:
            return json.loads(s[i:j+1])
        raise

def extract_job_json(*,
    job_text: str,
    job_title: Optional[str] = None,
    company: Optional[str] = None,
    job_url: Optional[str] = None,
    published_at: Optional[str] = None,
    max_retries: int = 6,
    temperature: Optional[float] = None,    # None이면 파라미터 미전송
    max_completion_tokens: int = 10000,     # ← 동일 시그니처 유지
    request_id: Optional[str] = None) -> Dict[str, Any]:
    """
    - 글로벌 레이트리미터로 모든 시도(재시도 포함) 속도 제어
    - finish_reason=length 감지 시 입력 클립 강화를 통해 재시도
    - request_id로 로그 식별
    """
    client = OpenAI(api_key=OPENAI_API_KEY)  # ← 하드코딩 키 사용

    # 클리핑 파라미터(길이 에러시 점진 축소)
    clip_limit = 30000
    min_clip   = 18000
    token_cap  = max_completion_tokens  # ← 동일 변수명 유지 (아래 max_tokens에 매핑)

    backoff = 1.0
    use_temperature = temperature is not None

    for attempt in range(max_retries + 1):
        try:
            clipped = _clip_text(job_text, clip_limit)
            prompt = build_user_prompt(clipped, job_title, company, job_url, published_at)

            kwargs = dict(
                model=MODEL,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT.strip()},
                    {"role": "user",   "content": prompt},
                ],
                max_completion_tokens=token_cap,
            )
            if use_temperature:
                kwargs["temperature"] = temperature

            # 전역 레이트 리미터: 모든 호출 전 획득(재시도 포함)
            _GLOBAL_RL.acquire()

            resp = client.chat.completions.create(**kwargs)
            choice = resp.choices[0]
            raw = (choice.message.content or "").strip()
            finish = getattr(choice, "finish_reason", None)

            if not raw:
                _dump_debug(f"empty_{request_id or 'unknown'}", raw=raw, prompt=prompt, reason=f"finish_reason={finish}")
                raise RuntimeError(f"empty content (finish_reason={finish})")

            data = _safe_json_parse(raw)

            data.setdefault("title", job_title)
            data.setdefault("company", company)
            data.setdefault("url", job_url)
            data.setdefault("published_at", published_at)
            data.setdefault("version", "1.0")
            data.setdefault("jobReasoning", [])
            return data

        except Exception as e:
            msg = str(e).lower()

            # temperature 미지원 즉시 폴백
            if "unsupported" in msg and "temperature" in msg and use_temperature:
                print(f"  ⚠️[{request_id or '-'}] 모델이 temperature를 지원하지 않습니다. 제거 후 재시도합니다.")
                use_temperature = False
                continue

            # length/빈응답은 재시도
            retriable_substr = ["429","rate","temporar","timeout","500","502","503","504","empty content"]
            is_retriable = any(x in msg for x in retriable_substr) or ("length" in msg)

            if attempt < max_retries and is_retriable:
                # 길이 이슈면 더 세게 줄이고, 출력도 조금 낮춘다
                if "length" in msg and clip_limit > min_clip:
                    clip_limit = max(min_clip, int(clip_limit * 0.75))
                    token_cap  = max(800, int(token_cap * 0.85))
                wait = backoff + random.uniform(0.5, 1.5)  # 지터 확대 (동시 재시도 분산)
                print(f"  ! LLM 재시도 {attempt+1}/{max_retries}… {wait:.2f}s "
                      f"(id={request_id or '-'}, reason={msg[:60]}, clip≈{clip_limit}, max_tok={token_cap})")
                time.sleep(wait)
                backoff *= 1.8
                continue

            # 마지막 실패 → 스켈레톤
            skeleton = {
                "version": "1.0",
                "title": job_title,
                "company": company,
                "experience": {"min_years": None, "max_years": None, "career_level": None},
                "skills": [],
                "location": None,
                "education_level": None,
                "qualifications": [],
                "inferred": {
                    "required_competencies": {"summary": None, "points": [], "confidence": 0.0},
                    "talent_profile": {"summary": None, "traits": [], "confidence": 0.0},
                    "culture": {"keywords": [], "confidence": 0.0},
                },
                "published_at": published_at,
                "url": job_url,
                "jobReasoning": [],
                "meta": {"error": {"type": "llm_empty_or_nonjson", "detail": str(e)[:200]}},
            }
            return skeleton
