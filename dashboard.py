"""Streamlit dashboard.

The original refreshed with `time.sleep(1); st.rerun()`, which re-executes
the whole script — every query, every chart — once a second. Here the live
panel is a `@st.fragment(run_every=...)`, so only that fragment re-runs and
the rest of the page stays put.
"""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from devpulse.config import SAMPLE_INTERVAL
from devpulse.schema import engine, init_db
from devpulse.topology import detect
from devpulse.workload import analyse

st.set_page_config(page_title="Dev-Pulse", page_icon="⚡", layout="wide")

init_db()
TOPOLOGY = detect()

WINDOW = 120  # samples held in the live view


@st.cache_data(ttl=2)
def load_metrics(limit: int = WINDOW) -> pd.DataFrame:
    df = pd.read_sql(
        "SELECT timestamp, cpu_total, p_cores_avg, e_cores_avg, gpu_usage, "
        "ram_gb, ram_percent, net_download_speed, net_upload_speed, session_id "
        f"FROM metrics ORDER BY timestamp DESC LIMIT {int(limit)}",
        engine,
    )
    return df.iloc[::-1].reset_index(drop=True)  # chronological for plotting


@st.cache_data(ttl=2)
def load_hogs() -> pd.DataFrame:
    return pd.read_sql(
        "SELECT name, cpu_percent, memory_mb FROM process_hogs "
        "WHERE timestamp = (SELECT MAX(timestamp) FROM process_hogs) "
        "ORDER BY cpu_percent DESC",
        engine,
    )


st.title("⚡ Dev-Pulse")
st.caption(
    f"Apple Silicon telemetry — {TOPOLOGY.performance} performance + "
    f"{TOPOLOGY.efficiency} efficiency cores"
)


@st.fragment(run_every=max(SAMPLE_INTERVAL, 1.0))
def live_panel() -> None:
    df = load_metrics()

    if df.empty:
        st.info(
            "No samples yet. Start the collector:\n\n"
            "```bash\npython cli.py collect\n```"
        )
        return

    latest = df.iloc[-1]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("CPU", f"{latest['cpu_total']:.0f}%")

    gpu = latest["gpu_usage"]
    # None means the GPU could not be sampled — distinct from a real 0%.
    c2.metric("GPU", "n/a" if pd.isna(gpu) else f"{gpu:.0f}%")

    c3.metric("RAM", f"{latest['ram_gb']:.1f} GB", f"{latest['ram_percent']:.0f}%")
    c4.metric("Network ↓", f"{latest['net_download_speed']:.1f} MB/s")

    tab_cores, tab_memory, tab_processes = st.tabs(["Cores", "Memory & network", "Processes"])

    with tab_cores:
        cols = ["p_cores_avg", "e_cores_avg"]
        if not df["gpu_usage"].isna().all():
            cols.append("gpu_usage")
        fig = px.line(
            df,
            x="timestamp",
            y=cols,
            labels={"value": "Utilisation (%)", "timestamp": "", "variable": ""},
        )
        fig.update_yaxes(range=[0, 100])
        st.plotly_chart(fig, use_container_width=True)

    with tab_memory:
        fig = px.area(
            df,
            x="timestamp",
            y="ram_gb",
            labels={"ram_gb": "RAM (GB)", "timestamp": ""},
        )
        st.plotly_chart(fig, use_container_width=True)
        fig_net = px.line(
            df,
            x="timestamp",
            y=["net_download_speed", "net_upload_speed"],
            labels={"value": "MB/s", "timestamp": "", "variable": ""},
        )
        st.plotly_chart(fig_net, use_container_width=True)

    with tab_processes:
        hogs = load_hogs()
        if hogs.empty:
            st.caption("No process above the CPU threshold in the latest sample.")
        else:
            st.dataframe(
                hogs.rename(
                    columns={
                        "name": "Process",
                        "cpu_percent": "CPU %",
                        "memory_mb": "Memory (MB)",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )


live_panel()

# --- Workload analysis ---------------------------------------------------
st.divider()
st.subheader("Workload analysis")

run, verdict = analyse()
if run is None or verdict is None:
    st.caption(
        "No workload sessions recorded. Bracket a training run with "
        "`python cli.py start <label>` and `python cli.py stop` to get a "
        "bottleneck analysis here."
    )
else:
    state = "running" if run.is_open else f"{run.duration_seconds:.0f}s"
    st.markdown(f"**{run.label}** · {state}")
    if run.notes:
        st.caption(run.notes)

    tone = {
        "gpu": st.success,
        "cpu": st.warning,
        "memory": st.error,
        "io-or-idle": st.info,
        "unknown": st.info,
    }[verdict.bottleneck]
    tone(f"**{verdict.bottleneck.upper()}** ({verdict.confidence} confidence) — {verdict.summary}")

    if verdict.evidence:
        st.dataframe(
            pd.DataFrame(
                {"metric": list(verdict.evidence), "value": list(verdict.evidence.values())}
            ),
            use_container_width=True,
            hide_index=True,
        )
    for rec in verdict.recommendations:
        st.markdown(f"- {rec}")
