"""The sampling loop.

Changes versus the original collector, all of which were real defects:

* `except:` caught everything including KeyboardInterrupt, so Ctrl-C could
  not stop the process cleanly. Now narrowed to the psutil errors that
  genuinely occur when a process exits mid-iteration.
* `psutil.cpu_percent()` was called twice per iteration — once with
  `percpu=True` and once without. The second call measures the interval
  since the first, so the "total" was computed over a near-zero window and
  was not comparable to the per-core figures. Now derived from one reading.
* Committed on every sample. Now batched (see COMMIT_EVERY).
* Nothing ever deleted rows, so the database grew without limit. A prune
  sweep now runs periodically.
* Core split was hardcoded to the M2 Max layout; now detected (topology.py).
"""
from __future__ import annotations

import signal
import sys
import time
from datetime import datetime

import psutil

from .config import (
    COMMIT_EVERY,
    HOG_CPU_THRESHOLD,
    HOG_LIMIT,
    PRUNE_EVERY_SAMPLES,
    SAMPLE_INTERVAL,
)
from .gpu import GPUSampler
from .schema import ProcessHog, Session, SystemMetric, init_db, prune
from .topology import detect
from .workload import current_session_id


def top_processes(limit: int = HOG_LIMIT, threshold: float = HOG_CPU_THRESHOLD) -> list[dict]:
    """Processes above the CPU threshold, hottest first."""
    hogs: list[dict] = []
    for proc in psutil.process_iter(["pid", "name", "cpu_percent", "memory_info"]):
        try:
            cpu = proc.info["cpu_percent"]
            if cpu is None or cpu <= threshold:
                continue
            mem_info = proc.info["memory_info"]
            hogs.append(
                {
                    "pid": proc.info["pid"],
                    "name": proc.info["name"] or "unknown",
                    "cpu": cpu,
                    "mem": mem_info.rss / (1024 * 1024) if mem_info else 0.0,
                }
            )
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            # The process exited or is protected — expected, not exceptional.
            continue
    return sorted(hogs, key=lambda h: h["cpu"], reverse=True)[:limit]


def run(interval: float = SAMPLE_INTERVAL) -> None:
    """Sample until interrupted."""
    init_db()
    topology = detect()
    gpu = GPUSampler()
    session = Session()

    stopping = False

    def handle_signal(signum, frame):
        nonlocal stopping
        stopping = True
        _ = signum, frame

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    print(
        f"Dev-Pulse collector: {topology.performance}P + {topology.efficiency}E cores, "
        f"GPU {'enabled' if gpu.available else 'unavailable'}, {interval}s interval."
    )
    if not gpu.available and gpu.last_error:
        print(f"  note: {gpu.last_error}")

    # Prime psutil's per-process CPU counters; the first reading is always 0.
    for proc in psutil.process_iter(["cpu_percent"]):
        try:
            proc.cpu_percent()
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue

    last_net = psutil.net_io_counters()
    pending = 0
    samples = 0

    try:
        while not stopping:
            # One blocking reading serves both the per-core and total figures.
            per_core = psutil.cpu_percent(interval=interval, percpu=True)
            if stopping:
                break

            cpu_total = sum(per_core) / len(per_core) if per_core else 0.0
            p_avg, e_avg = topology.split(per_core)

            now_net = psutil.net_io_counters()
            elapsed = interval or 1.0
            down = (now_net.bytes_recv - last_net.bytes_recv) / (1024 * 1024) / elapsed
            up = (now_net.bytes_sent - last_net.bytes_sent) / (1024 * 1024) / elapsed
            last_net = now_net

            memory = psutil.virtual_memory()
            run_id = current_session_id()
            stamp = datetime.now()

            session.add(
                SystemMetric(
                    timestamp=stamp,
                    cpu_total=cpu_total,
                    p_cores_avg=p_avg,
                    e_cores_avg=e_avg,
                    gpu_usage=gpu.sample(),
                    ram_gb=memory.used / (1024**3),
                    ram_percent=memory.percent,
                    net_download_speed=down,
                    net_upload_speed=up,
                    session_id=run_id,
                )
            )

            for hog in top_processes():
                session.add(
                    ProcessHog(
                        timestamp=stamp,
                        pid=hog["pid"],
                        name=hog["name"],
                        cpu_percent=hog["cpu"],
                        memory_mb=hog["mem"],
                        session_id=run_id,
                    )
                )

            pending += 1
            samples += 1

            if pending >= COMMIT_EVERY:
                session.commit()
                pending = 0

            if samples % PRUNE_EVERY_SAMPLES == 0:
                removed = prune(session)
                if removed:
                    print(f"  pruned {removed:,} expired rows")
    finally:
        try:
            session.commit()
        finally:
            session.close()
        print("\nDev-Pulse collector stopped.")


if __name__ == "__main__":
    sys.exit(run())
