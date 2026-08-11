"""macOS menu-bar launcher.

Optional convenience wrapper around the CLI. The original launched the
collector and dashboard but never checked whether they were already
running, so repeated clicks spawned duplicate collectors all writing to the
same database.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

try:
    import rumps
except ImportError:  # pragma: no cover - optional dependency
    print("rumps is not installed. Use the CLI instead:  python cli.py collect")
    sys.exit(1)

ROOT = Path(__file__).resolve().parent


class DevPulse(rumps.App):
    def __init__(self) -> None:
        super().__init__("⚡")
        self.collector: subprocess.Popen | None = None
        self.dashboard: subprocess.Popen | None = None

    def _alive(self, proc: subprocess.Popen | None) -> bool:
        return proc is not None and proc.poll() is None

    @rumps.clicked("Start Dev-Pulse")
    def start(self, _) -> None:
        if self._alive(self.collector):
            rumps.notification("Dev-Pulse", "Already running", "Collector is active.")
            return

        self.collector = subprocess.Popen(
            [sys.executable, "cli.py", "collect"], cwd=ROOT
        )
        self.dashboard = subprocess.Popen(
            ["streamlit", "run", "dashboard.py"], cwd=ROOT
        )
        rumps.notification("Dev-Pulse", "Status", "Collector and dashboard started.")

    @rumps.clicked("Stop Dev-Pulse")
    def stop(self, _) -> None:
        stopped = False
        for proc in (self.collector, self.dashboard):
            if self._alive(proc):
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                stopped = True
        self.collector = self.dashboard = None
        rumps.notification(
            "Dev-Pulse", "Status", "Stopped." if stopped else "Nothing was running."
        )

    @rumps.clicked("Quit")
    def quit_app(self, _) -> None:
        self.stop(None)
        rumps.quit_application()


if __name__ == "__main__":
    DevPulse().run()
