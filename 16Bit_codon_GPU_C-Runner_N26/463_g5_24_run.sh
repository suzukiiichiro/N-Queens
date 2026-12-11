#!/usr/bin/env bash
# 463_g5_24_run.sh -- ./463Py_kernel_maxd16_final -g 5 24 in one go: the clock record (every 5 s), the run under script, the stop of
#   the record, the sha of the results of N=19 .. 24, and the tarball. Nothing is to be pasted while it runs.
# Run:  bash 463_g5_24_run.sh          (about 4 h 45 min: N=24 about 4 h 8 min.  NMIN / NMAX change the range.)
# Out:  463_g5_24_stdout.log, 463_g5_24_clk.csv, 463_g5_24_sha.txt, 463_crunner_logs/  ->  463_g5_24_logs.tar.gz
set -u
REV=463; BIN="./${REV}Py_kernel_maxd16_final"; NMIN="${NMIN:-5}"; NMAX="${NMAX:-24}"; TAG="${REV}_g${NMIN}_${NMAX}"; CL="${REV}_crunner_logs"
[[ -x "$BIN" ]] || { echo "no $BIN in this directory"; exit 1; }
command -v script >/dev/null || { echo "no 'script' command"; exit 1; }
apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr -d ' ')"
[[ -z "$apps" ]] || { echo "the GPU is in use: $apps"; exit 1; }
TS="$(date +%Y%m%d_%H%M%S)"
[[ -d "$CL" ]] && mv "$CL" "${CL}.before_${TS}"
for f in "${TAG}_stdout.log" "${TAG}_clk.csv" "${TAG}_sha.txt" "${TAG}_logs.tar.gz"; do [[ -e "$f" ]] && mv "$f" "$f.before_${TS}"; done
echo "time,sm_mhz,mem_mhz,power_w,temp_c,util_pct" > "${TAG}_clk.csv"
( while true; do nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader,nounits 2>/dev/null; sleep 5; done ) >> "${TAG}_clk.csv" 2>/dev/null &
CLK_PID=$!
trap 'kill "$CLK_PID" 2>/dev/null' EXIT
MARK="$(mktemp)"
echo "started $(date -Is): $BIN -g $NMIN $NMAX"
script -q -e -c "$BIN -g $NMIN $NMAX" "${TAG}_stdout.log"; RC=$?
kill "$CLK_PID" 2>/dev/null; wait "$CLK_PID" 2>/dev/null; trap - EXIT
echo "ended $(date -Is): rc=$RC"
: > "${TAG}_sha.txt"
for n in $(seq 19 "$NMAX"); do
  for f in "/tmp/crunner_N${n}_results.bin" "/tmp/crunner_N${n}_results_reordered.bin"; do
    [[ -s "$f" && "$f" -nt "$MARK" ]] && sha256sum "$f" >> "${TAG}_sha.txt"
  done
done
rm -f "$MARK"
{ echo "rc=$RC"; echo "ended=$(date -Is)"; } >> "${TAG}_sha.txt"
tar czf "${TAG}_logs.tar.gz" "${TAG}_stdout.log" "${TAG}_clk.csv" "${TAG}_sha.txt" "$CL" 2>/dev/null && echo "tarball: ${TAG}_logs.tar.gz"
exit "$RC"
