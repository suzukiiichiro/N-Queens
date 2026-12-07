#!/usr/bin/env bash
# 456_night_g5_24_b24.sh -- after the adoption of 456: the long run of the production, then the rule at N=24.
#   1. ./456Py_kernel_maxd16_final -g 5 24   (N=19 / 20 on this kernel for the first time; N=24: a new production value,
#                                             about 5 h 17 min if 452's 20,325,846 ms x 0.936 holds)
#   2. B24 = ./456_kernel_maxd16_b (-DQMRV_FSC=3, 455's b) at N=24, 64 x 1120, against the N=24 of step 1 (about 5 h 10 min)
#   HARD at N=24 of both: the oracle 227,514,171,973,736 and MATCH. B24's results.bin must be step 1's.
#   REGISTERED: G24 is 0.925 .. 0.950 x 452's 20,325,846 ms.  B24 is 0.970 .. 0.995 x G24 (456's B23: 0.9872 x G23, with the
#     SM clock at 1710 MHz against G23's 1688: the b build drew 1.7 W less and stayed under the 300 W limit).
#   The clocks and the power of the two N=24 runs are printed next to the times: read the ratio with them.
#
# Run:  bash 456_night_g5_24_b24.sh 2>&1 | tee 456_night_stdout.log        (about 11 hours; B24=0 leaves step 2 out: about 6)
set -u
REV=456; PY_BIN="${REV}Py_kernel_maxd16_final"; CU_BIN="${REV}_kernel_maxd16"; BB="${CU_BIN}_b"; CU_SRC="${CU_BIN}.cu"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"; ARCH="${ARCH:-sm_86}"; B24="${B24:-1}"; NMIN="${NMIN:-5}"; NMAX=24; CLK_INTERVAL="${CLK_INTERVAL:-5}"
ORACLE24=227514171973736; PROD24=20325846; SHA24="${SHA24:-ca1aecec}"
IN24="constellations_N24_7.bin.soa_ref_361.bin.d16only_415.bin.sched394f.bin"
TS="$(date +%Y%m%d_%H%M%S)"; LOGDIR="${REV}_night_${TS}"; mkdir -p "$LOGDIR"
ratio() { awk -v a="$1" -v b="$2" 'BEGIN{ if (b+0 == 0) print "nan"; else printf "%.4f", a/b }'; }
field() { grep -o "$2=[0-9.]*" "$1" 2>/dev/null | head -1 | cut -d= -f2; }
hms() { awk -v k="${1:-0}" 'BEGIN{printf "%d:%02d:%04.1f", int(k/3600000), int(k/60000)%60, (k/1000)%60}'; }
locate() { for d in . ../15Bit_codon_GPU_C-Runner; do [[ -s "$d/$1" ]] && { echo "$d/$1"; return; }; done; }
clk_start() { echo "time,sm_mhz,mem_mhz,power_w,temp_c,util_pct" > "$1"
  ( while true; do nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader,nounits 2>/dev/null; sleep "$CLK_INTERVAL"; done ) >> "$1" 2>/dev/null &
  CLK_PID=$!; }
clk_stop() { kill "$CLK_PID" 2>/dev/null; wait "$CLK_PID" 2>/dev/null || true; }
# mean SM clock / power / temperature of the last SECONDS seconds of a clock file (busy samples only)
clk_tail() { python3 - "$1" "$2" "$CLK_INTERVAL" <<'PYEOF'
import sys
rows = []
for l in open(sys.argv[1]).read().split('\n')[1:]:
    c = l.split(',')
    try:
        if len(c) >= 6: rows.append((float(c[1]), float(c[3]), float(c[4]), float(c[5])))
    except ValueError:
        pass
n = max(1, int(float(sys.argv[2]) / float(sys.argv[3])))
r = [x for x in rows[-n:] if x[3] > 50]
if len(r) < 2: print("no reading")
else: print("SM %.1f MHz, %.1f W, %.0f C (%d samples)" % (sum(x[0] for x in r) / len(r), sum(x[1] for x in r) / len(r), sum(x[2] for x in r) / len(r), len(r)))
PYEOF
}
finish() { tar czf "${LOGDIR}.tar.gz" "$LOGDIR" 2>/dev/null && echo "tarball: ${LOGDIR}.tar.gz"; exit "${1:-0}"; }

for f in "$PY_BIN" "$CU_BIN"; do [[ -x "./$f" ]] || { echo "FAIL  ./$f is not here (run 456_validate.sh in this directory first)"; exit 1; }; done
INP24="$(locate "$IN24")"; [[ -n "$INP24" ]] || { echo "FAIL  $IN24 not found"; exit 1; }
if [[ "$B24" == "1" && ! -x "./$BB" ]]; then
  "$NVCC" -O3 -arch="$ARCH" -lineinfo -Xptxas -v -DQMRV_FSC=3 -o "$BB" "$CU_SRC" -lcuda > "$LOGDIR/05_nvcc_b.log" 2>&1
  [[ -x "./$BB" ]] && echo "OK    built ./$BB (-DQMRV_FSC=3)" || { echo "FAIL  ./$BB could not be built ($LOGDIR/05_nvcc_b.log)"; exit 1; }
fi
apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr -d ' ')"; [[ -z "$apps" ]] || { echo "FAIL  compute process(es) on the GPU: $apps"; exit 1; }
{ date -Is; nvidia-smi; sha256sum "$PY_BIN" "$CU_BIN" "$BB" "$CU_SRC" 2>/dev/null; } > "$LOGDIR/00_env.txt" 2>&1

echo; echo "=== 1. ./$PY_BIN -g $NMIN $NMAX   ($(date '+%m/%d %H:%M')) ==="
CL="${REV}_crunner_logs"; [[ -d "$CL" ]] && mv "$CL" "${CL}.before_${TS}"
touch "$LOGDIR/.g_start"; clk_start "$LOGDIR/${REV}_g${NMIN}_24_clk.csv"
"./$PY_BIN" -g "$NMIN" "$NMAX" 2>&1 | tee "$LOGDIR/${REV}_g${NMIN}_24_stdout.log"; G_RC=${PIPESTATUS[0]}
clk_stop; cp -r "$CL" "$LOGDIR/" 2>/dev/null || true
: > "$LOGDIR/${REV}_g${NMIN}_24_sha.txt"
for n in $(seq 19 24); do for o in /tmp/crunner_N${n}_results_reordered.bin /tmp/crunner_N${n}_results.bin; do [[ -s "$o" && "$o" -nt "$LOGDIR/.g_start" ]] && sha256sum "$o" >> "$LOGDIR/${REV}_g${NMIN}_24_sha.txt"; done; done
echo; echo "=== 1. readings ($(date '+%m/%d %H:%M'), rc=$G_RC) ==="
for n in $(seq 19 23); do lg="$CL/crunner_${CU_BIN}_N${n}.log"; [[ -s "$lg" ]] && echo "INFO  N=$n kernel_ms=$(field "$lg" kernel_ms) total_sum=$(field "$lg" total_sum) $(grep -o '\[gpu-run-correctness\] [A-Z]*' "$lg" | head -1)"; done
if grep -qE 'crunner-input-missing|crunner-unsupported|count-mismatch' "$CL/dispatch.log" 2>/dev/null; then echo "FAIL  dispatch.log: $(grep -E 'crunner-input-missing|crunner-unsupported|count-mismatch' "$CL/dispatch.log" | head -1 | cut -c1-200)"; fi
lg="$CL/crunner_${CU_BIN}_N24.log"; GK="$(field "$lg" kernel_ms)"; GT="$(field "$lg" total_sum)"
GO="$(ls -t /tmp/crunner_N24_results_reordered.bin /tmp/crunner_N24_results.bin 2>/dev/null | head -1)"; GS="-"; [[ -n "$GO" && "$GO" -nt "$LOGDIR/.g_start" ]] && GS="$(sha256sum "$GO" | cut -c1-8)"
if [[ -n "$GK" && "$GT" == "$ORACLE24" ]] && grep -q '\[gpu-run-correctness\] MATCH' "$lg" && grep -q 'qmrv_pb=1 qmrv_fsc=0' "$lg"; then
  echo "OK    G24 [N=24, 456, pb=1] kernel_ms=$GK ($(hms "$GK")) total_sum=$GT MATCH = $(ratio "$GK" "$PROD24") x 452's $PROD24 (registered 0.925 .. 0.950) | results sha $GS (production's $SHA24)"
  echo "INFO  G24 clock: $(clk_tail "$LOGDIR/${REV}_g${NMIN}_24_clk.csv" "$(awk -v k="$GK" 'BEGIN{printf "%d", k/1000}')")"
else echo "FAIL  G24: total_sum=${GT:-?} (oracle $ORACLE24), kernel_ms=${GK:-?}, or the log lacks MATCH / qmrv_pb=1 qmrv_fsc=0 ($lg)"; finish 1; fi
[[ "$B24" == "1" ]] || { echo "INFO  B24 left out"; finish 0; }

echo; echo "=== 2. B24 = ./$BB at N=24, 64 x 1120   ($(date '+%m/%d %H:%M')) ==="
apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr -d ' ')"; [[ -z "$apps" ]] || { echo "INFO  compute process(es) on the GPU ($apps): B24 left out"; finish 0; }
clk_start "$LOGDIR/${REV}_B24_clk.csv"
env -u NQ_PAD_MB -u NQ_CARVEOUT -u NQ_EXTRA_CTX -u NQ_LAYOUT -u NQ_REC_OUT NQ_BLOCK=64 NQ_MAX_BLOCKS=1120 NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 \
  timeout --signal=TERM --kill-after=60s 9h "./$BB" 24 "$INP24" "$LOGDIR/B24_results.bin" "$ORACLE24" > "$LOGDIR/cell_B24.log" 2>&1; B_RC=$?
clk_stop
BK="$(field "$LOGDIR/cell_B24.log" kernel_ms)"; BT="$(field "$LOGDIR/cell_B24.log" total_sum)"; BS="-"
[[ -s "$LOGDIR/B24_results.bin" ]] && BS="$(sha256sum "$LOGDIR/B24_results.bin" | cut -c1-8)"; rm -f "$LOGDIR/B24_results.bin"
if [[ "$B_RC" == "0" && -n "$BK" && "$BT" == "$ORACLE24" ]] && grep -q '\[gpu-run-correctness\] MATCH' "$LOGDIR/cell_B24.log" && grep -q 'qmrv_pb=1 qmrv_fsc=3' "$LOGDIR/cell_B24.log" && grep -q '\[gpu-config\] BLOCK=64 MAX_BLOCKS=1120 ' "$LOGDIR/cell_B24.log"; then
  echo "OK    B24 [N=24, 456 b, pb=1 fsc=3] kernel_ms=$BK ($(hms "$BK")) total_sum=$BT MATCH = $(ratio "$BK" "$GK") x G24 (registered 0.970 .. 0.995; B23 was 0.9872 x G23) = $(ratio "$BK" "$PROD24") x 452's"
  echo "INFO  B24 clock: $(clk_tail "$LOGDIR/${REV}_B24_clk.csv" "$(awk -v k="$BK" 'BEGIN{printf "%d", k/1000}')")"
  [[ "$BS" == "$GS" ]] && echo "OK    B24's results.bin is G24's (sha $BS)" || echo "FAIL  B24's results.bin (sha $BS) is not G24's ($GS)"
else echo "FAIL  B24: rc=$B_RC total_sum=${BT:-?} (oracle $ORACLE24), kernel_ms=${BK:-?}, or the log lacks MATCH / 64x1120 / qmrv_pb=1 qmrv_fsc=3 ($LOGDIR/cell_B24.log)"; finish 1; fi
finish 0
