"""Apple Silicon core-topology detection.

The original collector hardcoded the M2 Max layout:

    e_avg, p_avg = sum(cores[:4]) / 4, sum(cores[4:]) / 8

Those divisors are correct for an M2 Max (4 efficiency + 8 performance
cores) and wrong for every other chip — an M1 is 4+4, an M3 Max is 4+12.
On the wrong machine it silently reports averages computed over the wrong
number of cores, which is worse than failing.

This module asks the kernel instead. `hw.perflevel0` is the highest
performance tier and `hw.perflevel1` the efficiency tier; on non-Apple
hardware neither exists and we degrade to treating every core the same.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass

from .config import EFFICIENCY_CORES_FIRST


def _sysctl_int(name: str) -> int | None:
    """Read an integer sysctl, returning None when it isn't available."""
    try:
        out = subprocess.check_output(
            ["sysctl", "-n", name],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        )
    except (subprocess.SubprocessError, OSError):
        return None
    try:
        return int(out.decode().strip())
    except ValueError:
        return None


@dataclass(frozen=True)
class CoreTopology:
    """How many cores of each class this machine has, and where they sit."""

    performance: int
    efficiency: int
    efficiency_first: bool = True

    @property
    def total(self) -> int:
        return self.performance + self.efficiency

    @property
    def heterogeneous(self) -> bool:
        """True when the chip has distinct performance and efficiency tiers."""
        return self.performance > 0 and self.efficiency > 0

    def split(self, per_core: list[float]) -> tuple[float, float]:
        """Average `per_core` readings into (performance, efficiency) means.

        Falls back to (overall mean, overall mean) on uniform-core machines
        or when the reading length doesn't match the detected topology —
        returning something sane beats raising inside the sample loop.
        """
        if not per_core:
            return 0.0, 0.0

        if not self.heterogeneous or len(per_core) != self.total:
            overall = sum(per_core) / len(per_core)
            return overall, overall

        if self.efficiency_first:
            e_slice = per_core[: self.efficiency]
            p_slice = per_core[self.efficiency :]
        else:
            p_slice = per_core[: self.performance]
            e_slice = per_core[self.performance :]

        p_avg = sum(p_slice) / len(p_slice) if p_slice else 0.0
        e_avg = sum(e_slice) / len(e_slice) if e_slice else 0.0
        return p_avg, e_avg


def detect() -> CoreTopology:
    """Detect the running machine's core topology via sysctl."""
    performance = _sysctl_int("hw.perflevel0.logicalcpu")
    efficiency = _sysctl_int("hw.perflevel1.logicalcpu")

    if performance is None:
        # Not Apple Silicon (or sysctl unavailable): treat all cores alike.
        import psutil

        return CoreTopology(
            performance=psutil.cpu_count(logical=True) or 1,
            efficiency=0,
            efficiency_first=EFFICIENCY_CORES_FIRST,
        )

    return CoreTopology(
        performance=performance,
        efficiency=efficiency or 0,
        efficiency_first=EFFICIENCY_CORES_FIRST,
    )
