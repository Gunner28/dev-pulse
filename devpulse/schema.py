"""Database schema and session management.

Two changes matter versus the original single-file schema:

1. `timestamp` columns are indexed. Every dashboard query and every
   retention sweep filters or orders by time; without an index SQLite was
   doing a full scan of ~160k rows on each dashboard refresh.
2. A `WorkloadSession` table exists so samples can be attributed to a
   named run ("finetune-resnet-v3") instead of forming one undifferentiated
   stream. That attribution is what makes the bottleneck analysis possible.
"""
from __future__ import annotations

from datetime import datetime, timedelta

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    create_engine,
    delete,
)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

from .config import DB_URL, RETENTION_HOURS

Base = declarative_base()

# check_same_thread=False: the Streamlit dashboard reads from a different
# thread than the collector writes from.
engine = create_engine(DB_URL, connect_args={"check_same_thread": False})
Session = sessionmaker(bind=engine)


class WorkloadSession(Base):
    """A named window of time — typically one training or inference run.

    Tagging a run is what turns raw telemetry into an answerable question:
    "was this fine-tune GPU-bound, or was I starving the GPU on data
    loading?"
    """

    __tablename__ = "workload_sessions"

    id = Column(Integer, primary_key=True)
    label = Column(String, nullable=False, index=True)
    notes = Column(String, default="")
    started_at = Column(DateTime, default=datetime.now, index=True)
    ended_at = Column(DateTime, nullable=True)

    metrics = relationship("SystemMetric", back_populates="session")

    @property
    def is_open(self) -> bool:
        return self.ended_at is None

    @property
    def duration_seconds(self) -> float:
        end = self.ended_at or datetime.now()
        return (end - self.started_at).total_seconds()


class SystemMetric(Base):
    """One sample of whole-machine state."""

    __tablename__ = "metrics"

    id = Column(Integer, primary_key=True)
    timestamp = Column(DateTime, default=datetime.now, index=True)
    cpu_total = Column(Float)
    p_cores_avg = Column(Float)
    e_cores_avg = Column(Float)
    gpu_usage = Column(Float)
    ram_gb = Column(Float)
    ram_percent = Column(Float)
    net_download_speed = Column(Float)
    net_upload_speed = Column(Float)

    session_id = Column(Integer, ForeignKey("workload_sessions.id"), nullable=True, index=True)
    session = relationship("WorkloadSession", back_populates="metrics")


class ProcessHog(Base):
    """A process that exceeded the CPU threshold during a sample."""

    __tablename__ = "process_hogs"

    id = Column(Integer, primary_key=True)
    timestamp = Column(DateTime, default=datetime.now, index=True)
    pid = Column(Integer)
    name = Column(String, index=True)
    cpu_percent = Column(Float)
    memory_mb = Column(Float)
    is_p_core_bound = Column(Boolean, default=False)

    session_id = Column(Integer, ForeignKey("workload_sessions.id"), nullable=True, index=True)


def init_db() -> None:
    """Create tables and indexes if they do not already exist."""
    Base.metadata.create_all(engine)


def prune(session, retention_hours: float = RETENTION_HOURS) -> int:
    """Delete samples older than the retention window.

    Returns the number of rows removed. Rows belonging to a workload
    session are kept regardless of age — those were deliberately recorded
    and are the ones worth analysing later.
    """
    cutoff = datetime.now() - timedelta(hours=retention_hours)
    removed = 0
    for model in (SystemMetric, ProcessHog):
        result = session.execute(
            delete(model).where(model.timestamp < cutoff, model.session_id.is_(None))
        )
        removed += result.rowcount or 0
    session.commit()
    return removed
