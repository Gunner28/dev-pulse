# Changelog

## 0.2.0 — 2026-08-11

The first version worked on the machine it was written on. This release is
about making it correct on any machine, honest when it cannot measure
something, and useful for the job it was actually built for — watching
machine-learning workloads.

### Correctness fixes

**Hardcoded core topology.** The collector computed:

```python
e_avg, p_avg = sum(cores[:4]) / 4, sum(cores[4:]) / 8
```

Those divisors are right for an M2 Max (4 efficiency + 8 performance
cores) and wrong everywhere else — an M1 is 4+4, an M3 Max is 4+12. On the
wrong chip it silently averaged over the wrong number of cores and reported
a plausible-looking number. Core counts now come from
`sysctl hw.perflevel0/1.logicalcpu` at runtime (`devpulse/topology.py`),
with the ordering assumption stated explicitly and overridable via
`DEVPULSE_E_CORES_FIRST`. Covered by seven tests.

**CPU total measured over the wrong window.** Each iteration called
`psutil.cpu_percent()` twice — once with `percpu=True`, then again without.
The second call measures the interval *since the first*, which was
near-zero, so the "total" was not comparable to the per-core figures. Both
now derive from a single interval-bounded reading.

**Bare `except:` swallowed everything.** In `collector.py` and
`gpu_monitor.py`, `except:` caught `KeyboardInterrupt` and `SystemExit`
alongside real errors, so Ctrl-C could not reliably stop the loop. Now
narrowed to the specific `psutil` exceptions that occur when a process
exits mid-iteration, with explicit `SIGINT`/`SIGTERM` handling for clean
shutdown.

**Network speeds were per-sample deltas, not rates.** Byte deltas were
reported without dividing by elapsed time, so the figure changed meaning
whenever the interval changed. Now divided by the interval — genuinely
MB/s.

### Honesty about missing data

**GPU sampling failed silently.** `powermetrics` needs root; without a
sudoers entry the old code caught the failure and returned `0.0`, producing
a permanently idle-looking GPU indistinguishable from a genuinely idle one.
The sampler now returns `None` when it cannot measure, disables itself
after an auth failure, and surfaces the reason. The dashboard shows `n/a`,
and the bottleneck analysis lowers its confidence rather than concluding
"GPU idle".

### Resource management

**Unbounded database growth.** Nothing ever deleted a row. The working
database had reached 67,299 metric rows and 158,728 process rows — 17 MB
and climbing. A retention sweep now runs periodically
(`DEVPULSE_RETENTION_HOURS`, default 72), and deliberately **never** prunes
samples attached to a workload session.

**Write amplification.** `session.commit()` ran on every sample. Writes are
now batched (`DEVPULSE_COMMIT_EVERY`, default 10) with a final flush on
shutdown.

**Missing indexes.** Every dashboard query and retention sweep filters or
orders by `timestamp`, against an unindexed column. `timestamp`, `name`,
and `session_id` are now indexed.

**Dashboard re-ran the entire script every second.** `time.sleep(1)`
followed by `st.rerun()` re-executed every query and re-rendered every
chart. Replaced with a `@st.fragment(run_every=...)` live panel so only
that fragment refreshes, plus a short-TTL query cache.

**Duplicate collectors.** The menu-bar app spawned a new collector on every
click without checking whether one was already running, so repeated clicks
produced several processes writing to the same database. It now checks
liveness, and terminates cleanly with a kill fallback.

### New capability — workload sessions

The reason the project exists is watching training runs, but nothing in the
first version let you attribute samples to a run. Added:

- `WorkloadSession` model, with samples tagged to the open session.
- `cli.py start` / `stop` / `report` / `sessions`, and a `track()` context
  manager that closes the session even if training raises.
- `devpulse/analysis.py` — classifies a session as **GPU-bound**,
  **CPU-bound**, **memory-bound**, or **I/O-or-idle**, returning the
  evidence and concrete next steps.

The classifier is deliberately rule-based and traceable: memory pressure is
evaluated first because a swapping machine makes CPU and GPU look busy when
they are stalled; a starved accelerator (high CPU, low GPU) is called out
explicitly because it is the most common and most fixable failure.

### Structure

Flat scripts became a `devpulse/` package with configuration centralised in
`config.py` and every value overridable by environment variable. Added a
`cli.py` entry point, 20 tests, `.gitignore`, and this changelog.

`utils.py` (an unused `terminate_process` helper) was removed — it was
never imported.

### Repository hygiene

The project had no `.gitignore`. A first commit would have published
`devpulse.db` — 17 MB containing the name of every process run on the
machine, including a password manager — plus two virtual environments and a
screenshot. All now ignored.

---

## 0.1.0 — initial version

Menu-bar launcher, `psutil` collector, SQLite storage via SQLAlchemy, and a
Streamlit dashboard with CPU/GPU/RAM metrics and a process table.
