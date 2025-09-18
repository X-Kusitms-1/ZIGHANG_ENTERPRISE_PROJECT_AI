from __future__ import annotations
import asyncio, json, time, random
from pathlib import Path
from typing import List, Optional, Dict
from concurrent.futures import ThreadPoolExecutor
from functools import partial

try:
    from .llm_extractorOpenAi import extract_job_json
except ImportError:
    from llm_extractorOpenAi import extract_job_json

# ===== Azure 버전과 동일한 파라미터/로직 유지 =====
START_IDX    = 0        # 포함
END_IDX      = 22104     # 포함
CONCURRENCY  = 10       # 동시에 돌릴 작업 개수
JITTER_SECS  = (0.0, 0.25)  # 각 호출 전 랜덤 지터로 버스트 완화
OVERWRITE    = False
DRY_RUN      = False

SCRIPT_DIR  = Path(__file__).resolve().parent
INPUT_DIR   = SCRIPT_DIR / "ocr_texts"      # jobReasoning/ocr_texts
OUTPUT_DIR  = SCRIPT_DIR / "output"         # jobReasoning/output
NDJSON_PATH = OUTPUT_DIR / f"llm_extracted_{START_IDX}-{END_IDX}.ndjson"
LOG_PATH    = OUTPUT_DIR / "llm_run_log.tsv"

def _numeric_sort_key(p: Path):
    try:
        return (0, int(p.stem))
    except:
        return (1, p.name)

def _load_text(p: Path) -> str:
    s = p.read_text(encoding="utf-8", errors="ignore")
    s = "\n".join(line.strip() for line in s.splitlines())
    return s.strip()

async def worker(name: str,
                 q: "asyncio.Queue[Path]",
                 io_lock: asyncio.Lock,
                 stats: Dict[str, int],
                 pool: ThreadPoolExecutor):

    loop = asyncio.get_running_loop()

    try:
        while True:
            path: Optional[Path] = await q.get()

            # 종료 마커: 여기서만 task_done() 하고 즉시 반환(=finally 안 타게)
            if path is None:
                q.task_done()
                return

            stem = path.stem
            out_json = OUTPUT_DIR / f"{stem}.json"

            try:
                # 이미 있으면 스킵 (여기서는 task_done() 호출하지 않음)
                if out_json.exists() and not OVERWRITE:
                    async with io_lock:
                        LOG_PATH.open("a", encoding="utf-8").write(
                            f"{time.strftime('%Y-%m-%d %H:%M:%S')}\tSKIP\t{path.name}\n"
                        )
                        print(f"[{name}] {path.name}  → 스킵(이미 존재)")
                        stats["skip"] += 1
                    continue

                if DRY_RUN:
                    async with io_lock:
                        print(f"[{name}] {path.name}  ← (dry-run)")
                    continue

                # 레이트 조절용 지터 (취소되면 바깥에서 CancelledError 처리)
                if JITTER_SECS and JITTER_SECS[1] > 0:
                    await asyncio.sleep(random.uniform(JITTER_SECS[0], JITTER_SECS[1]))

                text = await loop.run_in_executor(pool, _load_text, path)

                callable_ = partial(
                    extract_job_json,
                    job_text=text,
                    job_title=None,
                    company=None,
                    job_url=None,
                    published_at=None,
                    request_id=stem,  # 있으면 디버그에 유용
                )

                data = await loop.run_in_executor(pool, callable_)

                # 메타 주입
                data.setdefault("meta", {})
                data["meta"]["source_file"] = path.name
                data["meta"]["source_index"] = int(stem)

                # 파일 기록(직렬화)
                async with io_lock:
                    out_json.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
                    NDJSON_PATH.open("a", encoding="utf-8").write(json.dumps(data, ensure_ascii=False) + "\n")

                    is_warn = isinstance(data.get("meta", {}).get("error"), dict)
                    status = "WARN" if is_warn else "OK"
                    LOG_PATH.open("a", encoding="utf-8").write(
                        f"{time.strftime('%Y-%m-%d %H:%M:%S')}\t{status}\t{path.name}\n"
                    )
                    print(f"[{name}] {path.name}  → {status}")

                    stats["ok"] += 1
                    if is_warn:
                        stats["warn"] += 1

            except Exception as e:
                msg = str(e).replace("\n", " ")[:300]
                async with io_lock:
                    LOG_PATH.open("a", encoding="utf-8").write(
                        f"{time.strftime('%Y-%m-%d %H:%M:%S')}\tERR\t{path.name}\t{msg}\n"
                    )
                    print(f"[{name}] {path.name}  → FAIL: {msg}")
                stats["err"] += 1

            finally:
                # 작업 하나 완료 카운트는 여기서 한 번만
                q.task_done()

    except asyncio.CancelledError:
        # 워커 취소 시 조용히 종료
        return

async def main():
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[DEBUG] script_dir = {SCRIPT_DIR}")
    print(f"[DEBUG] input_dir  = {INPUT_DIR}")
    print(f"[DEBUG] output_dir = {OUTPUT_DIR}")

    txt_files: List[Path] = list(INPUT_DIR.glob("*.txt")) + list(INPUT_DIR.glob("*.TXT"))
    all_files: List[Path] = sorted(set(txt_files), key=_numeric_sort_key)

    print(f"[DEBUG] found {len(all_files)} *.txt in input_dir")
    if all_files[:5]:
        print("[DEBUG] sample files:", ", ".join(p.name for p in all_files[:5]))

    targets: List[Path] = []
    for p in all_files:
        try:
            n = int(p.stem)
        except:
            continue
        if START_IDX <= n <= END_IDX:
            targets.append(p)

    total = len(targets)
    if total == 0:
        print(f"[!] 대상 없음: range={START_IDX}..{END_IDX} in {INPUT_DIR}")
        return

    NDJSON_PATH.touch(exist_ok=True)
    LOG_PATH.touch(exist_ok=True)

    q: asyncio.Queue[Path] = asyncio.Queue()
    for p in targets:
        q.put_nowait(p)

    for _ in range(CONCURRENCY):
        q.put_nowait(None)

    io_lock = asyncio.Lock()
    stats = {"ok": 0, "warn": 0, "err": 0, "skip": 0}

    print(f"대상 파일: {total}개 (range {START_IDX}..{END_IDX}), concurrency={CONCURRENCY}")

    with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
        workers = [
            asyncio.create_task(worker(f"W{idx+1}", q, io_lock, stats, pool))
            for idx in range(CONCURRENCY)
        ]
        t0 = time.time()
        await q.join()  # 모든 작업 완료 대기

        for w in workers:
            if not w.done():
                w.cancel()
        await asyncio.gather(*workers, return_exceptions=True)

        t1 = time.time()

    print(f"\n요약: OK={stats['ok']} (WARN={stats['warn']}), ERR={stats['err']}, SKIP={stats['skip']}, 총={total}, 시간={t1-t0:.1f}s")
    print(f"NDJSON: {NDJSON_PATH}")
    print(f"JSON out: {OUTPUT_DIR}")

if __name__ == "__main__":
    asyncio.run(main())
