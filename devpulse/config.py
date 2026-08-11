"""Central configuration for Dev-Pulse.

Every tunable lives here so the rest of the codebase stays declarative and
testable. Values can be overridden with environment variables, which keeps
the collector configurable without editing code.
"""
from __future__ import annotations

import os
from pathlib import Path

# --- Paths ---------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = Path(os.environ.get("DEVPULSE_DB", PROJECT_ROOT / "devpulse.db"))
DB_URL = f"sqlite:///{DB_PATH}"

# --- Sampling ------------------------------------------------------------
# Seconds between samples. psutil needs a non-zero interval to compute a
# meaningful CPU percentage, so this doubles as the measurement window.
SAMPLE_INTERVAL = float(os.environ.get("DEVPULSE_INTERVAL", "1.0"))

# Rows are buffered and flushed in batches. Committing on every sample was
# the single biggest source of write amplification in the original version.
COMMIT_EVERY = int(os.environ.get("DEVPULSE_COMMIT_EVERY", "10"))

# A process must exceed this CPU percentage to be recorded as a "hog".
HOG_CPU_THRESHOLD = float(os.environ.get("DEVPULSE_HOG_THRESHOLD", "5.0"))
HOG_LIMIT = int(os.environ.get("DEVPULSE_HOG_LIMIT", "5"))

# --- Retention -----------------------------------------------------------
# Unbounded growth was a real defect: ~67k metric rows and ~159k hog rows
# accumulated into a 17 MB database. Samples older than this are pruned.
RETENTION_HOURS = float(os.environ.get("DEVPULSE_RETENTION_HOURS", "72"))
PRUNE_EVERY_SAMPLES = int(os.environ.get("DEVPULSE_PRUNE_EVERY", "600"))

# --- GPU -----------------------------------------------------------------
# `powermetrics` requires root. Without a passwordless sudoers entry the GPU
# sampler is disabled rather than silently reporting 0.0% forever.
GPU_ENABLED = os.environ.get("DEVPULSE_GPU", "1") not in {"0", "false", "False"}
GPU_TIMEOUT = float(os.environ.get("DEVPULSE_GPU_TIMEOUT", "5.0"))

# --- Core topology -------------------------------------------------------
# Apple Silicon exposes efficiency cores first in Darwin's CPU numbering,
# then performance cores. Counts are read from sysctl at runtime (see
# topology.py); this flag only controls the ordering assumption, so a future
# chip that reverses it can be handled without a code change.
EFFICIENCY_CORES_FIRST = os.environ.get("DEVPULSE_E_CORES_FIRST", "1") not in {"0", "false", "False"}

# --- Bottleneck analysis -------------------------------------------------
# Thresholds used to classify what limited a workload. Deliberately
# conservative: a run is only called GPU-bound if the GPU is genuinely busy.
GPU_BOUND_THRESHOLD = float(os.environ.get("DEVPULSE_GPU_BOUND", "70.0"))
CPU_BOUND_THRESHOLD = float(os.environ.get("DEVPULSE_CPU_BOUND", "70.0"))
MEMORY_PRESSURE_GB = float(os.environ.get("DEVPULSE_MEM_PRESSURE_GB", "0.0"))  # 0 = auto (90% of total)
