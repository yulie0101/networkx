#!/usr/bin/env bash
# Preflight check for the Gabow benchmark package. Read-only except for a
# throwaway venv test in a temp directory (deleted at the end).
# Prints everything and writes it to preflight.txt next to this script.

cd "$(dirname "$0")" || exit 1
OUT="preflight.txt"

{
echo "=== Preflight $(date '+%Y-%m-%d %H:%M:%S %Z') ==="
echo

echo "--- OS"
if [ -r /etc/os-release ]; then . /etc/os-release; echo "distro: ${PRETTY_NAME:-unknown}"; fi
echo "kernel: $(uname -srm)"
echo "user: $(id -un)   home: $HOME"
echo "uptime/load: $(uptime 2>/dev/null)"
echo "logged-in users: $(who 2>/dev/null | wc -l)"
echo

echo "--- CPU"
if command -v lscpu >/dev/null 2>&1; then
  lscpu | grep -E '^(Model name|Architecture|CPU\(s\)|Thread\(s\) per core|Core\(s\) per socket|Socket\(s\)|CPU max MHz|NUMA node\(s\))'
else
  grep -m1 'model name' /proc/cpuinfo
fi
echo "nproc (usable cores): $(nproc 2>/dev/null)"
echo

echo "--- Memory"
free -h 2>/dev/null || grep -E 'MemTotal|MemAvailable' /proc/meminfo
echo "ulimit -v (virtual memory limit): $(ulimit -v)"
echo

echo "--- Disk (this directory and \$HOME)"
df -h . "$HOME" 2>/dev/null | awk 'NR==1 || !seen[$0]++'
echo

echo "--- Python"
for py in python3 python3.12 python3.13 python3.11 python3.10 python; do
  if command -v "$py" >/dev/null 2>&1; then
    echo "$py -> $(command -v "$py"): $("$py" -V 2>&1)"
  fi
done
PY=$(command -v python3 || command -v python)
if [ -n "$PY" ]; then
  echo "pip: $("$PY" -m pip --version 2>&1 | head -1)"
  TMPV=$(mktemp -d 2>/dev/null || echo "/tmp/preflight_venv_$$")
  VERR="$("$PY" -m venv "$TMPV/v" 2>&1)"
  if [ -x "$TMPV/v/bin/python" ]; then
    echo "venv: works"
    if "$TMPV/v/bin/python" -m pip --version >/dev/null 2>&1; then
      echo "pip inside a new venv: works"
    else
      echo "pip inside a new venv: MISSING (python3-venv / ensurepip not installed?)"
    fi
  else
    echo "venv: FAILS: $(echo "$VERR" | grep -v '^\s*$' | tail -2 | tr '\n' ' ')"
  fi
  rm -rf "$TMPV"
  for mod in numpy matplotlib networkx; do
    "$PY" - "$mod" <<'EOF' 2>/dev/null || echo "system python module $mod: not installed"
import importlib, sys
m = importlib.import_module(sys.argv[1])
print(f"system python module {sys.argv[1]}: {getattr(m, '__version__', '?')} ({m.__file__})")
EOF
  done
else
  echo "python3: NOT FOUND"
fi
echo

echo "--- Tools"
for t in git uv curl wget tar nohup screen tmux; do
  if command -v "$t" >/dev/null 2>&1; then echo "$t: $(command -v "$t")"; else echo "$t: not found"; fi
done
echo

echo "--- Internet"
check_url() {
  if command -v curl >/dev/null 2>&1; then
    curl -sS -o /dev/null --max-time 10 -w "%{http_code}" "$1" 2>/dev/null
  elif [ -n "$PY" ]; then
    "$PY" -c "import urllib.request,sys; print(urllib.request.urlopen(sys.argv[1], timeout=10).status)" "$1" 2>/dev/null
  fi
}
for url in https://pypi.org/simple/pip/ https://files.pythonhosted.org https://github.com https://astral.sh/uv/install.sh; do
  code=$(check_url "$url")
  if [ -n "$code" ] && [ "$code" != "000" ]; then echo "$url: reachable (HTTP $code)"; else echo "$url: NOT reachable"; fi
done
echo "proxy env: http_proxy=${http_proxy:-} https_proxy=${https_proxy:-}"
echo
echo "=== End of preflight ==="
} 2>&1 | tee "$OUT"

echo
echo "Saved to $(pwd)/$OUT"
