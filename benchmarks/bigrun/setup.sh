#!/usr/bin/env bash
# Set up a Python environment for the benchmark, without root.
#
# Preferred: Python >= 3.12 (networkx's pyproject requires it). If the
# system has none, fetch uv (pip --user, or the release tarball from GitHub)
# and install a standalone Python 3.12 into $HOME, create .venv, and install
# networkx from ./src plus numpy and matplotlib.
# Fallback without internet: run with the system Python (>= 3.10 works: the
# code we run uses no 3.11+ features) and networkx from ./src via PYTHONPATH.
#
# Writes run_env.sh (sourced by run.sh) and setup_report.txt.

cd "$(dirname "$0")" || exit 1
PKG="$(pwd)"
exec > >(tee setup_report.txt) 2>&1
echo "=== setup $(date '+%Y-%m-%d %H:%M:%S %Z') in $PKG ==="
COMMIT="$(cat COMMIT.txt 2>/dev/null || echo unknown)"
echo "package commit: $COMMIT"

ver_at_least() {  # ver_at_least PYTHON MAJOR MINOR
  "$1" -c "import sys; sys.exit(0 if sys.version_info >= ($2, $3) else 1)" 2>/dev/null
}
online() {
  if command -v curl >/dev/null 2>&1; then
    curl -sS -o /dev/null --max-time 10 https://pypi.org/simple/pip/ 2>/dev/null
  else
    python3 -c "import urllib.request; urllib.request.urlopen('https://pypi.org/simple/pip/', timeout=10)" 2>/dev/null
  fi
}
die() { echo; echo "SETUP FAILED: $*"; exit 1; }

SYSPY="$(command -v python3 || command -v python || true)"
echo "system python: ${SYSPY:-none} $([ -n "$SYSPY" ] && "$SYSPY" -V 2>&1)"
ONLINE=no
if online; then ONLINE=yes; fi
echo "internet (pypi.org): $ONLINE"

PY=""; MODE=""; CHARTS=yes; EXTRA_PYTHONPATH=""

# 1. A Python >= 3.12 already on the system?
for cand in python3.13 python3.12 python3; do
  p="$(command -v "$cand" || true)"
  if [ -n "$p" ] && ver_at_least "$p" 3 12; then PY312="$p"; break; fi
done

# 2. Otherwise, with internet: uv + standalone Python 3.12 in $HOME.
UV="$(command -v uv || true)"
if [ -z "${PY312:-}" ] && [ "$ONLINE" = yes ]; then
  if [ -z "$UV" ] && [ -n "$SYSPY" ] && "$SYSPY" -m pip --version >/dev/null 2>&1; then
    echo "installing uv with pip --user ..."
    "$SYSPY" -m pip install --user --quiet uv && UV="$("$SYSPY" -c 'import sysconfig; print(sysconfig.get_path("scripts", "posix_user"))')/uv"
    [ -x "$UV" ] || UV=""
  fi
  if [ -z "$UV" ]; then
    case "$(uname -m)" in
      x86_64) TRIPLE=x86_64-unknown-linux-gnu ;;
      aarch64|arm64) TRIPLE=aarch64-unknown-linux-gnu ;;
      *) TRIPLE="" ;;
    esac
    if [ -n "$TRIPLE" ] && command -v curl >/dev/null 2>&1; then
      echo "downloading uv release tarball for $TRIPLE ..."
      mkdir -p "$HOME/.local/uv-bin"
      curl -LsSf "https://github.com/astral-sh/uv/releases/latest/download/uv-$TRIPLE.tar.gz" \
        | tar -xz -C "$HOME/.local/uv-bin" --strip-components=1 \
        && UV="$HOME/.local/uv-bin/uv"
    fi
  fi
  if [ -n "$UV" ] && [ -x "$UV" ]; then
    echo "uv: $UV ($("$UV" --version))"
    "$UV" python install 3.12 && PY312="$("$UV" python find 3.12)"
  else
    echo "could not get uv"
  fi
fi

if [ -n "${PY312:-}" ] && [ "$ONLINE" = yes ]; then
  echo "using Python >= 3.12: $PY312 ($("$PY312" -V 2>&1))"
  rm -rf .venv
  if [ -n "$UV" ]; then
    "$UV" venv -q -p "$PY312" .venv || die "could not create .venv"
    "$UV" pip install -q -p .venv/bin/python ./src numpy matplotlib || die "package install failed"
  else
    "$PY312" -m venv .venv || die "could not create .venv (python3-venv missing?)"
    .venv/bin/python -m pip install -q --upgrade pip
    .venv/bin/python -m pip install -q ./src numpy matplotlib || die "package install failed"
  fi
  PY="$PKG/.venv/bin/python"; MODE="installed (.venv, Python >= 3.12)"
elif [ -n "$SYSPY" ] && ver_at_least "$SYSPY" 3 10; then
  # 3. Fallback: system Python (>= 3.10) with networkx from ./src on PYTHONPATH.
  EXTRA_PYTHONPATH="$PKG/src"
  if [ "$ONLINE" = yes ] && "$SYSPY" -m venv .venv >/dev/null 2>&1 && .venv/bin/python -m pip --version >/dev/null 2>&1; then
    .venv/bin/python -m pip install -q numpy matplotlib || die "numpy/matplotlib install failed"
    PY="$PKG/.venv/bin/python"; MODE="system Python venv + PYTHONPATH=src (no Python 3.12 available)"
  else
    PY="$SYSPY"; MODE="system Python + PYTHONPATH=src (offline)"
    for mod in numpy matplotlib; do
      if ! "$PY" -c "import $mod" 2>/dev/null; then
        CHARTS=no
        echo "WARNING: $mod is not installed for $PY and cannot be installed offline."
      fi
    done
  fi
else
  die "no usable Python: need Python >= 3.10 on the system, or internet access to install Python 3.12 with uv."
fi

echo
echo "mode: $MODE"
echo "python: $PY ($("$PY" -V 2>&1))"

# Check that the networkx we import is ours (not a system networkx).
PYTHONPATH="$EXTRA_PYTHONPATH" "$PY" - <<'EOF' || die "networkx check failed"
import inspect, random, sys
import networkx as nx
print("networkx:", nx.__version__, "from", nx.__file__)
params = inspect.signature(nx.max_cardinality_matching_gabow).parameters
assert "_counters" in params, "this networkx is not the project version (no _counters)"
rng = random.Random(0)
for i in range(30):
    G = nx.gnm_random_graph(rng.randint(5, 60), rng.randint(5, 200), seed=i)
    a = nx.max_cardinality_matching_gabow(G)
    b = nx.max_weight_matching(G, maxcardinality=True)
    assert nx.is_matching(G, a) and len(a) == len(b), f"mismatch on graph {i}"
print("quick correctness check: 30 random graphs OK")
EOF

if [ "$CHARTS" = yes ]; then
  PYTHONPATH="$EXTRA_PYTHONPATH" "$PY" -c "import numpy, matplotlib; print('numpy', numpy.__version__, '/ matplotlib', matplotlib.__version__)" \
    || CHARTS=no
fi

cat > run_env.sh <<EOF
# Written by setup.sh on $(date '+%Y-%m-%d %H:%M:%S'); sourced by run.sh.
PY="$PY"
export PYTHONPATH="$EXTRA_PYTHONPATH"
export GABOW_COMMIT="$COMMIT"
CHARTS=$CHARTS
EOF

echo
echo "=== setup OK ==="
echo "run_env.sh written (PY=$PY, PYTHONPATH=${EXTRA_PYTHONPATH:-<none>}, charts=$CHARTS)"
if [ "$CHARTS" = no ]; then
  echo "NOTE: numpy/matplotlib are missing, so the run will collect the CSVs but"
  echo "cannot draw charts here. After collect.sh, draw them on another machine with"
  echo "  python bench/final_runs.py --config <config> --charts-only"
fi
echo "Next: ./run.sh config_smoke.json --foreground   (1-2 minutes)"
