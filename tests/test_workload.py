"""Tests for session lifecycle and retention.

Each test gets an isolated database via the DEVPULSE_DB environment
variable, so running the suite never touches real collected telemetry.
"""
from __future__ import annotations

import importlib
import os
from datetime import datetime, timedelta

import pytest


@pytest.fixture()
def devpulse(tmp_path, monkeypatch):
    """Reload the package against a throwaway database."""
    monkeypatch.setenv("DEVPULSE_DB", str(tmp_path / "test.db"))

    import devpulse.config
    import devpulse.schema
    import devpulse.workload

    importlib.reload(devpulse.config)
    importlib.reload(devpulse.schema)
    importlib.reload(devpulse.workload)

    devpulse.schema.init_db()
    return devpulse


def test_start_then_stop_closes_the_session(devpulse):
    run_id = devpulse.workload.start("training-run", notes="bs=64")

    assert devpulse.workload.current_session_id() == run_id
    assert devpulse.workload.stop() == run_id
    assert devpulse.workload.current_session_id() is None


def test_starting_a_session_closes_a_stale_open_one(devpulse):
    first = devpulse.workload.start("forgot-to-stop")
    second = devpulse.workload.start("next-run")

    assert devpulse.workload.current_session_id() == second

    session = devpulse.schema.Session()
    try:
        stale = session.get(devpulse.schema.WorkloadSession, first)
        assert stale.ended_at is not None
    finally:
        session.close()


def test_stop_without_an_open_session_returns_none(devpulse):
    assert devpulse.workload.stop() is None


def test_prune_removes_old_untagged_samples(devpulse):
    session = devpulse.schema.Session()
    try:
        session.add(
            devpulse.schema.SystemMetric(
                timestamp=datetime.now() - timedelta(hours=200), cpu_total=10.0
            )
        )
        session.add(devpulse.schema.SystemMetric(timestamp=datetime.now(), cpu_total=20.0))
        session.commit()

        removed = devpulse.schema.prune(session, retention_hours=72)

        assert removed == 1
        assert session.query(devpulse.schema.SystemMetric).count() == 1
    finally:
        session.close()


def test_prune_keeps_samples_belonging_to_a_session(devpulse):
    """Deliberately recorded runs are never aged out."""
    run_id = devpulse.workload.start("keep-me")
    session = devpulse.schema.Session()
    try:
        session.add(
            devpulse.schema.SystemMetric(
                timestamp=datetime.now() - timedelta(hours=500),
                cpu_total=10.0,
                session_id=run_id,
            )
        )
        session.commit()

        removed = devpulse.schema.prune(session, retention_hours=72)

        assert removed == 0
        assert session.query(devpulse.schema.SystemMetric).count() == 1
    finally:
        session.close()


def test_analyse_reports_a_verdict_for_a_recorded_session(devpulse):
    run_id = devpulse.workload.start("gpu-heavy")
    session = devpulse.schema.Session()
    try:
        for _ in range(5):
            session.add(
                devpulse.schema.SystemMetric(
                    cpu_total=30.0, gpu_usage=95.0, ram_percent=50.0, session_id=run_id
                )
            )
        session.commit()
    finally:
        session.close()
    devpulse.workload.stop()

    run, verdict = devpulse.workload.analyse(run_id)

    assert run.label == "gpu-heavy"
    assert verdict.bottleneck == "gpu"
