"""Bottleneck classification for a workload session.

This is the part that makes Dev-Pulse more than a pretty graph. Given the
samples recorded during a training run, it answers the question an engineer
actually has: *what was holding this run back?*

The classification is deliberately simple and explainable — no model, no
opaque scoring. Every verdict can be traced to the thresholds in config.py,
which matters more than sophistication when you are using the answer to
decide where to spend optimisation effort.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean

from .config import (
    CPU_BOUND_THRESHOLD,
    GPU_BOUND_THRESHOLD,
)


@dataclass
class Verdict:
    """The outcome of analysing one workload session."""

    bottleneck: str  # "gpu" | "cpu" | "memory" | "io-or-idle" | "unknown"
    confidence: str  # "high" | "medium" | "low"
    summary: str
    evidence: dict[str, float] = field(default_factory=dict)
    recommendations: list[str] = field(default_factory=list)


def _safe_mean(values: list[float]) -> float:
    clean = [v for v in values if v is not None]
    return mean(clean) if clean else 0.0


def classify(
    cpu_totals: list[float],
    gpu_usages: list[float | None],
    ram_percents: list[float],
    p_core_avgs: list[float] | None = None,
    e_core_avgs: list[float] | None = None,
) -> Verdict:
    """Classify what limited a workload from its recorded samples.

    Ordering matters: memory pressure is checked first because a machine
    that is swapping produces misleading CPU and GPU numbers — the cores
    look busy, but they are busy waiting.
    """
    if not cpu_totals:
        return Verdict(
            bottleneck="unknown",
            confidence="low",
            summary="No samples recorded for this session.",
        )

    cpu = _safe_mean(cpu_totals)
    ram = _safe_mean(ram_percents)
    gpu_readings = [g for g in gpu_usages if g is not None]
    gpu = _safe_mean(gpu_readings) if gpu_readings else 0.0
    gpu_visible = bool(gpu_readings)

    evidence = {"cpu_mean": round(cpu, 1), "ram_mean_percent": round(ram, 1)}
    if gpu_visible:
        evidence["gpu_mean"] = round(gpu, 1)
    if p_core_avgs:
        evidence["p_core_mean"] = round(_safe_mean(p_core_avgs), 1)
    if e_core_avgs:
        evidence["e_core_mean"] = round(_safe_mean(e_core_avgs), 1)

    # 1. Memory pressure invalidates the other signals, so test it first.
    if ram >= 90.0:
        return Verdict(
            bottleneck="memory",
            confidence="high",
            summary=(
                f"Memory-bound: RAM averaged {ram:.0f}% of capacity. On unified-memory "
                "Apple Silicon this throttles both CPU and GPU work."
            ),
            evidence=evidence,
            recommendations=[
                "Reduce batch size or enable gradient accumulation.",
                "Check for tensors retained across steps (a growing RSS between epochs).",
                "Prefer memory-mapped datasets over loading the corpus into RAM.",
            ],
        )

    # 2. GPU saturated — the healthy state for training.
    if gpu_visible and gpu >= GPU_BOUND_THRESHOLD:
        return Verdict(
            bottleneck="gpu",
            confidence="high",
            summary=(
                f"GPU-bound: GPU residency averaged {gpu:.0f}%. The accelerator is the "
                "limiting factor, which is usually where you want a training run to sit."
            ),
            evidence=evidence,
            recommendations=[
                "This is the efficient regime — optimise the model, not the pipeline.",
                "Consider mixed precision to raise throughput further.",
            ],
        )

    # 3. CPU pegged while GPU idles — the classic input-pipeline stall.
    if cpu >= CPU_BOUND_THRESHOLD and (not gpu_visible or gpu < 40.0):
        detail = f"GPU averaged only {gpu:.0f}%" if gpu_visible else "GPU sampling unavailable"
        return Verdict(
            bottleneck="cpu",
            confidence="high" if gpu_visible else "medium",
            summary=(
                f"CPU-bound: CPU averaged {cpu:.0f}% while {detail}. The accelerator is "
                "being starved — time is going to data loading or preprocessing."
            ),
            evidence=evidence,
            recommendations=[
                "Raise DataLoader worker count and enable prefetching.",
                "Move augmentation off the hot path, or cache it.",
                "Profile the input pipeline before touching the model.",
            ],
        )

    # 4. Nothing saturated: waiting on disk, network, or genuinely idle.
    if cpu < 40.0 and (not gpu_visible or gpu < 40.0):
        return Verdict(
            bottleneck="io-or-idle",
            confidence="medium",
            summary=(
                f"Neither CPU ({cpu:.0f}%) nor GPU was saturated. The run was likely "
                "waiting on disk or network I/O — or was idle for much of the window."
            ),
            evidence=evidence,
            recommendations=[
                "Check dataset read throughput, especially over a network mount.",
                "Confirm the session window matches the actual run.",
            ],
        )

    return Verdict(
        bottleneck="unknown",
        confidence="low",
        summary=(
            f"Mixed load (CPU {cpu:.0f}%, GPU {gpu:.0f}%) with no single clear limiter. "
            "Try a longer session, or split it around the phase you care about."
        ),
        evidence=evidence,
        recommendations=["Record a longer or more tightly scoped session."],
    )
