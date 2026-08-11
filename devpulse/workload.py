"""Workload session lifecycle — start, stop, and report on a named run.

Usage from Python, wrapping a training run:

    from devpulse.workload import track

    with track("finetune-resnet-v3", notes="bs=64, lr=3e-4"):
        train(model, loader)

Or from the terminal, around anything at all:

    python cli.py start finetune-resnet-v3
    ...
    python cli.py stop
    python cli.py report
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime

from .analysis import Verdict, classify
from .schema import Session, SystemMetric, WorkloadSession, init_db


def start(label: str, notes: str = "") -> int:
    """Open a workload session, closing any that were left open."""
    init_db()
    session = Session()
    try:
        for stale in session.query(WorkloadSession).filter(WorkloadSession.ended_at.is_(None)):
            stale.ended_at = datetime.now()

        run = WorkloadSession(label=label, notes=notes, started_at=datetime.now())
        session.add(run)
        session.commit()
        return run.id
    finally:
        session.close()


def stop() -> int | None:
    """Close the open session. Returns its id, or None if none was open."""
    session = Session()
    try:
        run = (
            session.query(WorkloadSession)
            .filter(WorkloadSession.ended_at.is_(None))
            .order_by(WorkloadSession.started_at.desc())
            .first()
        )
        if run is None:
            return None
        run.ended_at = datetime.now()
        session.commit()
        return run.id
    finally:
        session.close()


def current_session_id() -> int | None:
    """Id of the open session, if any — used by the collector to tag samples."""
    session = Session()
    try:
        run = (
            session.query(WorkloadSession)
            .filter(WorkloadSession.ended_at.is_(None))
            .order_by(WorkloadSession.started_at.desc())
            .first()
        )
        return run.id if run else None
    finally:
        session.close()


def analyse(session_id: int | None = None) -> tuple[WorkloadSession | None, Verdict | None]:
    """Analyse a session (default: the most recent one)."""
    session = Session()
    try:
        query = session.query(WorkloadSession)
        run = (
            query.filter(WorkloadSession.id == session_id).first()
            if session_id is not None
            else query.order_by(WorkloadSession.started_at.desc()).first()
        )
        if run is None:
            return None, None

        samples = (
            session.query(SystemMetric)
            .filter(SystemMetric.session_id == run.id)
            .order_by(SystemMetric.timestamp)
            .all()
        )
        verdict = classify(
            cpu_totals=[s.cpu_total for s in samples if s.cpu_total is not None],
            gpu_usages=[s.gpu_usage for s in samples],
            ram_percents=[s.ram_percent for s in samples if s.ram_percent is not None],
            p_core_avgs=[s.p_cores_avg for s in samples if s.p_cores_avg is not None],
            e_core_avgs=[s.e_cores_avg for s in samples if s.e_cores_avg is not None],
        )
        session.expunge(run)
        return run, verdict
    finally:
        session.close()


@contextmanager
def track(label: str, notes: str = ""):
    """Context manager that brackets a run with a session.

    The collector must be running separately for samples to be recorded;
    this only marks the window.
    """
    run_id = start(label, notes)
    try:
        yield run_id
    finally:
        stop()
