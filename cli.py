"""Dev-Pulse command line.

    python cli.py collect                      # start sampling (Ctrl-C to stop)
    python cli.py start finetune-v3 -n "bs=64" # open a workload session
    python cli.py stop                         # close it
    python cli.py report                       # analyse the latest session
    python cli.py sessions                     # list recorded sessions
    python cli.py prune                        # drop expired samples now
"""
from __future__ import annotations

import argparse
import sys

from devpulse import __version__
from devpulse.schema import Session, SystemMetric, WorkloadSession, init_db, prune
from devpulse.workload import analyse, start, stop


def cmd_collect(args: argparse.Namespace) -> int:
    from devpulse.collector import run

    run(interval=args.interval)
    return 0


def cmd_start(args: argparse.Namespace) -> int:
    run_id = start(args.label, args.notes)
    print(f"Session {run_id} open: {args.label}")
    print("Samples are now tagged. Run 'python cli.py stop' when the workload finishes.")
    return 0


def cmd_stop(_: argparse.Namespace) -> int:
    run_id = stop()
    if run_id is None:
        print("No open session.")
        return 1
    print(f"Session {run_id} closed. Run 'python cli.py report' to analyse it.")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    run, verdict = analyse(args.session_id)
    if run is None or verdict is None:
        print("No sessions recorded yet. Start one with 'python cli.py start <label>'.")
        return 1

    print(f"\n  {run.label}  (session {run.id})")
    if run.notes:
        print(f"  {run.notes}")
    print(f"  Duration: {run.duration_seconds:.0f}s")
    print(f"\n  Bottleneck: {verdict.bottleneck.upper()}  [confidence: {verdict.confidence}]")
    print(f"  {verdict.summary}\n")

    if verdict.evidence:
        print("  Evidence")
        for key, value in verdict.evidence.items():
            print(f"    {key:<20} {value}")

    if verdict.recommendations:
        print("\n  Suggested next steps")
        for rec in verdict.recommendations:
            print(f"    - {rec}")
    print()
    return 0


def cmd_sessions(_: argparse.Namespace) -> int:
    init_db()
    session = Session()
    try:
        runs = session.query(WorkloadSession).order_by(WorkloadSession.started_at.desc()).all()
        if not runs:
            print("No sessions recorded yet.")
            return 0
        for run in runs:
            count = (
                session.query(SystemMetric).filter(SystemMetric.session_id == run.id).count()
            )
            state = "open" if run.is_open else f"{run.duration_seconds:.0f}s"
            print(f"  [{run.id}] {run.label:<28} {state:>10}  {count:>6} samples")
    finally:
        session.close()
    return 0


def cmd_prune(_: argparse.Namespace) -> int:
    init_db()
    session = Session()
    try:
        removed = prune(session)
        print(f"Pruned {removed:,} expired rows.")
    finally:
        session.close()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="dev-pulse", description=__doc__)
    parser.add_argument("--version", action="version", version=f"dev-pulse {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_collect = sub.add_parser("collect", help="run the sampling loop")
    p_collect.add_argument("--interval", type=float, default=None)
    p_collect.set_defaults(func=cmd_collect)

    p_start = sub.add_parser("start", help="open a workload session")
    p_start.add_argument("label")
    p_start.add_argument("-n", "--notes", default="")
    p_start.set_defaults(func=cmd_start)

    sub.add_parser("stop", help="close the open session").set_defaults(func=cmd_stop)

    p_report = sub.add_parser("report", help="analyse a session")
    p_report.add_argument("session_id", nargs="?", type=int, default=None)
    p_report.set_defaults(func=cmd_report)

    sub.add_parser("sessions", help="list sessions").set_defaults(func=cmd_sessions)
    sub.add_parser("prune", help="delete expired samples").set_defaults(func=cmd_prune)

    args = parser.parse_args()
    if getattr(args, "interval", None) is None and args.command == "collect":
        from devpulse.config import SAMPLE_INTERVAL

        args.interval = SAMPLE_INTERVAL
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
