"""Empirical latency / throughput benchmark over real HTTP requests.

Usage:
    python -m serving.benchmark                       # starts its own uvicorn server
    python -m serving.benchmark --url http://127.0.0.1:8000 --requests 1000

Measures (all through the HTTP API, not by timing model.predict directly):
  1. Sequential single-transaction latency: p50/p95/p99/mean/max, req/s
  2. Concurrent single-transaction load (thread pool, N parallel clients)
  3. HTTP batch endpoint throughput (records/s)
  4. Offline batch CLI throughput (records/s) over the full test partition
Results -> reports/benchmark_results.json. These are LOCAL measurements, not a cloud SLA.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import requests

from src.config import RAW_INPUT_FEATURES, REPORT_DIR, SPLIT_DIR

ROOT = Path(__file__).resolve().parents[1]


def payloads(n: int, seed: int = 0) -> list[dict]:
    df = pd.read_csv(SPLIT_DIR / "test.csv")
    s = df.sample(n=n, replace=n > len(df), random_state=seed)
    return [{"transaction_id": f"bench-{i}", **{c: float(r[c]) for c in RAW_INPUT_FEATURES}}
            for i, (_, r) in enumerate(s.iterrows())]


def summarise(lat_ms: list[float], wall_s: float, n_ok: int) -> dict:
    a = np.array(lat_ms)
    return {
        "requests": len(a),
        "successful": n_ok,
        "total_time_s": round(wall_s, 3),
        "p50_ms": round(float(np.percentile(a, 50)), 3),
        "p95_ms": round(float(np.percentile(a, 95)), 3),
        "p99_ms": round(float(np.percentile(a, 99)), 3),
        "mean_ms": round(float(a.mean()), 3),
        "std_ms": round(float(a.std()), 3),
        "min_ms": round(float(a.min()), 3),
        "max_ms": round(float(a.max()), 3),
        "throughput_rps": round(len(a) / wall_s, 1),
    }


def timed_post(session: requests.Session, url: str, body: dict) -> tuple[float, bool]:
    t0 = time.perf_counter()
    r = session.post(url, json=body, timeout=10)
    return (time.perf_counter() - t0) * 1000, r.status_code == 200


def sequential(base: str, bodies: list[dict]) -> dict:
    s = requests.Session()
    lat, ok = [], 0
    t0 = time.perf_counter()
    for b in bodies:
        ms, good = timed_post(s, f"{base}/predict", b)
        lat.append(ms)
        ok += good
    return summarise(lat, time.perf_counter() - t0, ok)


def concurrent(base: str, bodies: list[dict], workers: int) -> dict:
    sessions = [requests.Session() for _ in range(workers)]

    def job(i_b):
        i, b = i_b
        return timed_post(sessions[i % workers], f"{base}/predict", b)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(job, enumerate(bodies)))
    wall = time.perf_counter() - t0
    out = summarise([r[0] for r in res], wall, sum(r[1] for r in res))
    out["concurrency"] = workers
    return out


def http_batch(base: str, bodies: list[dict], batch_size: int) -> dict:
    s = requests.Session()
    lat = []
    t0 = time.perf_counter()
    for i in range(0, len(bodies), batch_size):
        tb = time.perf_counter()
        r = s.post(f"{base}/predict/batch", json={"transactions": bodies[i:i + batch_size]}, timeout=60)
        r.raise_for_status()
        lat.append((time.perf_counter() - tb) * 1000)
    wall = time.perf_counter() - t0
    return {"records": len(bodies), "batch_size": batch_size, "batches": len(lat),
            "mean_batch_latency_ms": round(statistics.mean(lat), 2),
            "p95_batch_latency_ms": round(float(np.percentile(lat, 95)), 2),
            "records_per_second": round(len(bodies) / wall, 1)}


def offline_batch() -> dict:
    from serving.predict_batch import run

    out = REPORT_DIR / "batch_predictions_test.csv"
    runs = [run(str(SPLIT_DIR / "test.csv"), str(out)) for _ in range(3)]
    return {"rows": runs[0]["rows"], "runs": 3,
            "records_per_second_median": statistics.median(r["records_per_second"] for r in runs),
            "seconds_median": statistics.median(r["seconds"] for r in runs)}


def environment(workers: int) -> dict:
    cpu = platform.processor() or "unknown"
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    import fastapi
    import lightgbm
    import sklearn
    import uvicorn
    return {
        "cpu_model": cpu,
        "logical_cpus": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / 1e9, 1),
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "uvicorn_workers": workers,
        "server": f"uvicorn {uvicorn.__version__}, fastapi {fastapi.__version__}",
        "model": f"LightGBM {lightgbm.__version__} in sklearn {sklearn.__version__} Pipeline",
        "client": "python requests (keep-alive session), same host as server",
        "note": "Local empirical benchmark on a shared cloud container; not a production SLA.",
    }


def wait_ready(base: str, timeout: float = 30) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if requests.get(f"{base}/health", timeout=1).status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(0.3)
    raise SystemExit("API did not become healthy")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=None, help="Use an already-running API instead of starting one")
    ap.add_argument("--port", type=int, default=8077)
    ap.add_argument("--requests", type=int, default=1000)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()

    proc = None
    base = a.url
    if base is None:
        base = f"http://127.0.0.1:{a.port}"
        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "serving.app:app", "--host", "127.0.0.1", "--port", str(a.port),
             "--workers", str(a.workers), "--log-level", "warning"],
            cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env={**os.environ, "PYTHONPATH": str(ROOT)},
        )
    try:
        wait_ready(base)
        bodies = payloads(a.requests + a.warmup)
        warm, main_bodies = bodies[: a.warmup], bodies[a.warmup:]
        s = requests.Session()
        for b in warm:
            s.post(f"{base}/predict", json=b, timeout=10)
        results = {
            "environment": environment(a.workers),
            "warmup_requests": a.warmup,
            "sequential": sequential(base, main_bodies),
            "concurrent": concurrent(base, main_bodies, a.concurrency),
            "http_batch_endpoint": http_batch(base, payloads(10_000, seed=1), 500),
            "offline_batch_cli": offline_batch(),
            "server_metrics_snapshot": requests.get(f"{base}/metrics", timeout=5).json(),
        }
    finally:
        if proc:
            proc.terminate()
            proc.wait(timeout=10)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "benchmark_results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps({k: v for k, v in results.items() if k != "server_metrics_snapshot"}, indent=2))


if __name__ == "__main__":
    main()
