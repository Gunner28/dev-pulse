"""Tests for workload bottleneck classification."""
from __future__ import annotations

from devpulse.analysis import classify


def test_gpu_bound_run_is_the_healthy_case():
    verdict = classify(
        cpu_totals=[40.0] * 10,
        gpu_usages=[92.0] * 10,
        ram_percents=[55.0] * 10,
    )

    assert verdict.bottleneck == "gpu"
    assert verdict.confidence == "high"


def test_cpu_bound_run_flags_a_starved_accelerator():
    """High CPU with an idle GPU is the classic input-pipeline stall."""
    verdict = classify(
        cpu_totals=[95.0] * 10,
        gpu_usages=[12.0] * 10,
        ram_percents=[50.0] * 10,
    )

    assert verdict.bottleneck == "cpu"
    assert any("DataLoader" in r for r in verdict.recommendations)


def test_memory_pressure_wins_over_cpu_and_gpu_signals():
    """Swapping makes cores look busy; memory must be diagnosed first."""
    verdict = classify(
        cpu_totals=[95.0] * 10,
        gpu_usages=[95.0] * 10,
        ram_percents=[97.0] * 10,
    )

    assert verdict.bottleneck == "memory"


def test_idle_machine_reported_as_io_or_idle():
    verdict = classify(
        cpu_totals=[5.0] * 10,
        gpu_usages=[2.0] * 10,
        ram_percents=[30.0] * 10,
    )

    assert verdict.bottleneck == "io-or-idle"


def test_missing_gpu_readings_lower_confidence_but_still_classify():
    """GPU sampling needs root; absence must not be read as an idle GPU."""
    verdict = classify(
        cpu_totals=[95.0] * 10,
        gpu_usages=[None] * 10,
        ram_percents=[50.0] * 10,
    )

    assert verdict.bottleneck == "cpu"
    assert verdict.confidence == "medium"
    assert "gpu_mean" not in verdict.evidence


def test_no_samples_returns_unknown_rather_than_raising():
    verdict = classify(cpu_totals=[], gpu_usages=[], ram_percents=[])

    assert verdict.bottleneck == "unknown"
    assert verdict.confidence == "low"


def test_evidence_is_populated_for_traceability():
    verdict = classify(
        cpu_totals=[80.0, 90.0],
        gpu_usages=[10.0, 20.0],
        ram_percents=[40.0, 50.0],
        p_core_avgs=[85.0, 95.0],
        e_core_avgs=[20.0, 30.0],
    )

    assert verdict.evidence["cpu_mean"] == 85.0
    assert verdict.evidence["gpu_mean"] == 15.0
    assert verdict.evidence["p_core_mean"] == 90.0
