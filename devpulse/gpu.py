"""Apple Silicon GPU utilisation sampling via `powermetrics`.

`powermetrics` needs root. The original version wrapped the whole call in a
bare `except:` and returned 0.0% on any failure, so a machine without the
sudoers entry reported a permanently idle GPU that looked like real data.

Here the failure is detected once, reported, and the sampler disables
itself — `available` tells the caller whether a reading means anything.
"""
from __future__ import annotations

import re
import shutil
import subprocess

from .config import GPU_ENABLED, GPU_TIMEOUT

_GPU_RESIDENCY = re.compile(r"GPU (?:active|HW active) residency:\s+(?P<usage>\d+(?:\.\d+)?)%")


class GPUSampler:
    """Samples GPU active residency, degrading honestly when unavailable."""

    def __init__(self, enabled: bool = GPU_ENABLED) -> None:
        self.available = enabled and shutil.which("powermetrics") is not None
        self.last_error: str | None = None
        if enabled and not self.available:
            self.last_error = "powermetrics not found on PATH"

    def sample(self) -> float | None:
        """Return GPU residency percent, or None when unavailable.

        None is deliberately distinct from 0.0: one means "we cannot see the
        GPU", the other means "the GPU is genuinely idle".
        """
        if not self.available:
            return None

        try:
            out = subprocess.check_output(
                ["sudo", "-n", "powermetrics", "-n", "1", "--samplers", "gpu_power"],
                stderr=subprocess.STDOUT,
                timeout=GPU_TIMEOUT,
            ).decode(errors="replace")
        except subprocess.TimeoutExpired:
            self.last_error = "powermetrics timed out"
            return None
        except subprocess.CalledProcessError as exc:
            # `sudo -n` fails immediately rather than hanging on a prompt.
            self.last_error = (
                "powermetrics needs passwordless sudo; GPU sampling disabled. "
                "See README (GPU access) to enable it."
            )
            self.available = False
            _ = exc
            return None
        except OSError as exc:
            self.last_error = f"powermetrics unavailable: {exc}"
            self.available = False
            return None

        match = _GPU_RESIDENCY.search(out)
        if not match:
            self.last_error = "could not parse powermetrics output"
            return None

        self.last_error = None
        return float(match.group("usage"))
