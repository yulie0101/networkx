# Gabow vs Edmonds benchmark on a Linux machine

This package runs `bench/final_runs.py` on random sparse and dense graphs. It measures:

- running times of Edmonds (`max_weight_matching(G, maxcardinality=True)`) and Gabow with the greedy start on and off, back to back on the same graph;
- operation counts for both Gabow variants.

When the run finishes, it draws the charts and writes summary tables. It needs no root access and no C++.

## Commands, in order

```bash
# 0. Copy the package to the machine and unpack it (from your own computer)
scp gabow_bigrun_<commit>.tar.gz USER@HOST:~
ssh USER@HOST
tar -xzf gabow_bigrun_<commit>.tar.gz
cd gabow_bigrun

# 1. Check the machine: OS, CPU, RAM, disk, Python, pip/venv, git, internet.
#    Writes preflight.txt. Read it before choosing a config (step 4).
./preflight.sh

# 2. Set up Python (no root). Writes run_env.sh and setup_report.txt.
./setup.sh

# 3. Smoke test, in the foreground (1-2 minutes): collection, size
#    checks, summary tables and the charts in results_smoke/charts/.
./run.sh config_smoke.json --foreground

# 4. The real run, in the background (survives logging out):
./run.sh config_full.json        # same plan as the laptop run
#   or: ./run.sh config_large.json   # bigger; see "Configs" below

# 5. While it runs:
./run.sh status                  # running? last log lines, rows so far
tail -f logs/latest.log          # follow the log (Ctrl-C stops following, not the run)

# 6. When it is done (or any time, to take a snapshot):
./collect.sh                     # -> bigrun_results_<host>_<date>.tar.gz
exit
scp USER@HOST:~/gabow_bigrun/bigrun_results_*.tar.gz .
```

## Stopping and resuming

- `./run.sh stop` stops the run, including its Edmonds worker process.
- Starting the same config again (`./run.sh config_full.json`) resumes it. Every result is appended to `results_*/times.csv` and `ops.csv` as soon as it is measured, and rows that are already there are skipped. The same applies after a crash or a reboot.
- Only one run at a time: `run.sh` refuses to start while `run.pid` points to a live process.

## What `setup.sh` does

networkx's `pyproject.toml` requires Python ≥ 3.12. The code that is run here also works on Python 3.10: it was checked with Python 3.10.22, and `test_matching.py` passed (458 tests).

1. **Python ≥ 3.12 already installed, and internet access:** creates `.venv` and installs `./src` (the project's networkx), numpy and matplotlib.
2. **Only an older Python, with internet:** gets `uv`, either with `pip install --user uv` or as the release tarball from GitHub into `~/.local/uv-bin`. Then installs a standalone Python 3.12 into `~/.local/share/uv/python`, and continues as in case 1.
3. **No usable Python 3.12 and no internet:** uses the system Python (needs ≥ 3.10) with `PYTHONPATH=src`.
   - If numpy or matplotlib are missing, the run still collects every CSV but cannot draw charts. Draw them afterwards on another machine with `python bench/final_runs.py --config config_full.json --charts-only`, run from the unpacked results.
   - If there is no Python ≥ 3.10 at all, `setup.sh` stops and says so.

In every case `setup.sh` checks two things:

- the imported networkx is the project version, not a system networkx;
- 30 random graphs give the same matching size as `max_weight_matching`.

## Configs

| File                | Plan                                                                                                                                          | Notes                                                                                                    |
| ------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| `config_smoke.json` | 2 graphs per point, tiny sizes, 1 min Edmonds timeout                                                                                         | 1-2 minutes                                                                                              |
| `config_full.json`  | 10 graphs per point. Sparse m = 3n, 5n, 10n: Edmonds up to 20,000 nodes, Gabow alone at 50,000 and 100,000. Dense 25-100 %: up to 2,000 nodes | about 5.5 h on the laptop (i7-11390H); about 4 GB free RAM                                               |
| `config_large.json` | as full, plus sparse Edmonds at 30,000 and 40,000, Gabow alone up to 500,000, dense up to 3,000 nodes; 45 min Edmonds timeout                 | possibly well over a day: stops starting new graphs after 48 h (rerun to continue). About 10 GB free RAM |

The config keys are:

- `graphs_per_point`;
- `sparse_cs`, `sparse_sizes`, `sparse_gabow_only`;
- `sparse_late`: how many of the largest sparse sizes run last;
- `dense_ps`, `dense_sizes`;
- `edmonds_timeout_min`;
- `time_budget_hours` (`null` means no limit);
- `outdir`, relative to the config file.

**Order.** The run goes size by size across all families, smallest first. Then the largest dense size, then the Gabow-only sparse sizes, and the largest sparse Edmonds runs last. If an Edmonds call times out, Edmonds is skipped for the rest of that size and for all larger sizes of that family. Gabow still runs.

**Single-threaded.** One graph at a time, with the three algorithms back to back. Edmonds runs in a worker process so it can be stopped at the timeout, but never in parallel with Gabow. numpy/BLAS threads are set to 1. For steadier timings, run when the machine is otherwise idle; `preflight.txt` shows the load and the number of logged-in users.

## Output

- `results_<config>/`:
  - `times.csv`, `ops.csv`: one row per graph and algorithm;
  - `env.json`: machine, Python, networkx, commit and config;
  - `summary.csv`, `summary.md`: medians and ranges;
  - `charts/`: the time and complexity charts.
- `logs/`: one log per start (`logs/latest.log` is the newest).
- `preflight.txt`, `setup_report.txt`, `COMMIT.txt`: the machine and the exact code version.
