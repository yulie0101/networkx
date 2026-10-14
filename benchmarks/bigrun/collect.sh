#!/usr/bin/env bash
# Pack results, charts, preflight/setup reports, logs, configs and the
# commit hash into one .tar.gz in this directory. Safe to run while a run is
# in progress (it packs whatever is on disk).

cd "$(dirname "$0")" || exit 1
NAME="bigrun_results_$(hostname -s 2>/dev/null || echo host)_$(date +%Y%m%d_%H%M%S).tar.gz"
ITEMS=()
for f in results_*/ logs/ preflight.txt setup_report.txt run_env.sh COMMIT.txt config_*.json; do
  [ -e "$f" ] && ITEMS+=("$f")
done
[ ${#ITEMS[@]} -gt 0 ] || { echo "nothing to collect yet"; exit 1; }
tar -czhf "$NAME" "${ITEMS[@]}"
echo "packed: $(pwd)/$NAME ($(du -h "$NAME" | cut -f1))"
echo "contents:"; tar -tzf "$NAME" | sed 's#/.*##' | sort | uniq -c
