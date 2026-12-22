"""Download PSAI (anaisleila/computer-use-data-psai, MIT) into downloads/psai/.

  python -I tools/psai_download.py events   # only the columns the pipeline uses (~100 MB of 7.9 GB; skips screenshots)
  python -I tools/psai_download.py videos   # all task videos (~17 GB), resumable, 8 at a time
The web-page snapshots (dom_snaps, 24 GB) are not downloaded: the pipeline does not use them.
"""
import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "anaisleila/computer-use-data-psai"
DEST = ROOT / "downloads" / "psai"
COLS = ["unique_data_id", "taskId", "task_name", "category", "application_website", "benchmark", "difficulty",
        "requires_login", "reasoning_steps", "video_file", "metadata", "events"]


def events():
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem(token=False)
    out = DEST / "events"
    out.mkdir(parents=True, exist_ok=True)
    shards = sorted(p for p in fs.ls(f"datasets/{REPO}/data", detail=False) if p.endswith(".parquet"))
    rows = 0
    for p in shards:
        dst = out / Path(p).name
        if dst.exists():
            rows += pq.ParquetFile(dst).metadata.num_rows
            print(f"  have {dst.name}", flush=True)
            continue
        t0 = time.time()
        with fs.open(p, "rb", block_size=4 * 2 ** 20) as f:
            table = pq.read_table(f, columns=COLS)
        pq.write_table(table, dst.with_suffix(".tmp"), compression="zstd")
        dst.with_suffix(".tmp").replace(dst)
        rows += table.num_rows
        print(f"  {dst.name}: {table.num_rows} tasks, {dst.stat().st_size / 1e6:.1f} MB in {time.time() - t0:.0f}s",
              flush=True)
    print(f"events done: {len(shards)} shards, {rows} tasks in {out}")


def videos(workers):
    # token=None: use HF_TOKEN if it is set (read-only is enough; faster than anonymous), else download anonymously
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    files = [f for f in api.list_repo_tree(REPO, repo_type="dataset", path_in_repo="videos", token=None)
             if f.path.endswith(".mp4")]
    todo = [f for f in files if not ((DEST / f.path).exists() and (DEST / f.path).stat().st_size == f.size)]
    total = sum(f.size for f in todo)
    print(f"{len(files)} videos listed, {len(todo)} to fetch ({total / 1e9:.2f} GB)", flush=True)
    done_b, done_n, t0 = 0, 0, time.time()

    def one(f):
        hf_hub_download(REPO, f.path, repo_type="dataset", local_dir=DEST, token=None)
        return f

    failed = []
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(one, f): f for f in todo}
        for fu in as_completed(futs):
            f = futs[fu]
            try:
                fu.result()
                done_b += f.size
                done_n += 1
            except Exception as e:  # keep going; a rerun fetches what failed
                failed.append(f.path)
                print(f"  failed {f.path}: {type(e).__name__}: {str(e)[:120]}", flush=True)
            if done_n % 100 == 0 or done_n == len(todo):
                el = time.time() - t0
                rate = done_b / el / 1e6 if el else 0
                left = (total - done_b) / 1e6 / rate / 60 if rate else 0
                print(f"  {done_n}/{len(todo)} videos, {done_b / 1e9:.2f} GB, {rate:.1f} MB/s, ~{left:.0f} min left",
                      flush=True)
    print(f"videos done: {done_n} fetched, {len(failed)} failed" + (" (rerun to retry)" if failed else ""))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["events", "videos"])
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    events() if a.what == "events" else videos(a.workers)
