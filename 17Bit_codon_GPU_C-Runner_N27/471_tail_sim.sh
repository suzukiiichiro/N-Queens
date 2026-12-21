#!/usr/bin/env bash
# 471_tail_sim.sh -- the tail at the end of a chunk, on the CPU: the kernel's shared queue replayed from N = 26's per-record
# results, for the file's order and for other orders of the records inside a chunk, and for other numbers of chunks. No GPU.
#
#   P  471_tail_sim pred: the look-ahead count of every record (a key that needs no results: for N = 27)           about 2 minutes
#   S  SAMPLE records, evenly spaced over the input, one by one through the kernel's CPU harness (-DQMRV_STATS):
#      trips of each; trips = A + B x result fitted over them (the model of a record's cost); their counts must be
#      the GPU's (HARD)                                                                                              about 10 minutes
#   M  471_tail_sim sim: as-is with K = 4 .. 256 chunks; with the run's K (64): the largest first / the smallest Q % last,
#      by the true result, by the look-ahead count, by the class mean, by the first row's candidates                about 5 minutes
# Output: tail_sim.tsv (one line a simulation), chunks_asis.tsv (the 64 chunks as the run had them: to be set against the
# measured kernel_ms and the measured tails off the machine), sample_trips.tsv.
# Times are scaled so that the as-is simulation with the run's K takes the run's kernel time (ACTUAL_MS).
#
# Run (where the N = 26 input and 469_g5_26_logs/N26/bins are):
#   bash 471_tail_sim.sh 2>&1 | tee 471_tail_sim_stdout.log          about 20 minutes on 8 vCPU; send 471_tail_sim_<time>.tar.gz
set -u
REV=471; N="${N:-26}"
INPUT="${INPUT:-constellations_N26_7.bin.soa_ref_361.bin.d18only_469.bin.sched394f.bin}"
RESULTS="${RESULTS:-469_g5_26_logs/N26/bins/N26_results_per_record.bin}"
CU_SRC="${CU_SRC:-470_kernel_maxd16.cu}"; CU_FLAGS="${CU_FLAGS:--DQMRV_N26=1}"; SIM_SRC="${SIM_SRC:-471_tail_sim.c}"
RUN_K="${RUN_K:-64}"; ACTUAL_MS="${ACTUAL_MS:-1274670653}"          # 469's N = 26 run: 64 chunks, the sum of their kernel_ms
KSWEEP="${KSWEEP:-4 8 16 32 64 128 256}"; KMORE="${KMORE:-128 256}"
SAMPLE="${SAMPLE:-120}"; LOOK="${LOOK:-3}"; A="${A:-1.48e8}"; B="${B:-1.963}"
THREADS="${THREADS:-71680}"; WARP="${WARP:-32}"; RMAX="${RMAX:-3.0}"
NCPU="${NCPU:-$(nproc)}"; CPU_TIMEOUT="${CPU_TIMEOUT:-60m}"
TS="$(date +%Y%m%d_%H%M%S)"; LOGDIR="${LOGDIR:-${REV}_tail_sim_${TS}}"
PASS=0; FAIL=0; FAILED=()
pass() { PASS=$((PASS+1)); echo "OK    $1"; }
fail() { FAIL=$((FAIL+1)); FAILED+=("$1"); echo "FAIL  $1: $2"; }
info() { echo "INFO  $1: $2"; }
finish() { rm -rf "$LOGDIR/tmp"; tar czf "${LOGDIR}.tar.gz" "$LOGDIR" 2>/dev/null && echo "tarball: ${LOGDIR}.tar.gz"; echo; echo "===== ${REV}_tail_sim summary ====="; echo "OK=$PASS  FAIL=$FAIL"; for c in "${FAILED[@]}"; do echo "  - $c"; done; [[ "$FAIL" -gt 0 ]] && exit 1; exit 0; }

for f in "$INPUT" "$RESULTS" "$SIM_SRC"; do [[ -s "$f" ]] && pass "file_present[$f]" || { fail "file_present[$f]" "missing"; exit 1; }; done
REC=$(( $(stat -Lc %s "$INPUT") / 28 ))
[[ $(( $(stat -Lc %s "$RESULTS") / 8 )) -eq "$REC" ]] && pass "results_are_the_input_s ($REC records)" || { fail "results" "$RESULTS has $(( $(stat -Lc %s "$RESULTS") / 8 )) values for $REC records"; exit 1; }
mkdir -p "$LOGDIR/tmp"; SIM="$LOGDIR/tmp/sim"; PRED="$LOGDIR/tmp/pred.bin"
gcc -O3 -march=native -fopenmp -o "$SIM" "$SIM_SRC" -lm > "$LOGDIR/gcc.log" 2>&1
[[ -x "$SIM" ]] && pass "simulator_built" || { fail "gcc" "$(grep -m2 error "$LOGDIR/gcc.log")"; finish; }

# ---- P: the look-ahead count of every record
T0=$(date +%s); "$SIM" pred "$N" "$INPUT" "$PRED" "$LOOK" > "$LOGDIR/pred.log" 2>&1
[[ "$(stat -c %s "$PRED" 2>/dev/null || echo 0)" -eq $(( REC * 4 )) ]] && pass "P_look_ahead_counted (L=$LOOK, $(( $(date +%s) - T0 )) s)" || { fail "P" "$(tail -1 "$LOGDIR/pred.log")"; finish; }

# ---- S: trips of SAMPLE records, one by one
if [[ "$SAMPLE" -ge 3 ]]; then
  if [[ ! -s "$CU_SRC" ]]; then fail "S" "$CU_SRC missing (SAMPLE=0 leaves the step out)"; finish; fi
  gcc -O2 -x c -DQMRV_STATS $CU_FLAGS -o "$LOGDIR/tmp/cpu" "$CU_SRC" -lm >> "$LOGDIR/gcc.log" 2>&1
  [[ -x "$LOGDIR/tmp/cpu" ]] && pass "cpu_harness_built ($CU_FLAGS)" || { fail "gcc_cpu" "$(grep -m2 error "$LOGDIR/gcc.log")"; finish; }
  T0=$(date +%s)
  python3 - "$INPUT" "$RESULTS" "$PRED" "$REC" "$SAMPLE" "$LOGDIR/tmp" <<'PYEOF'
import sys, struct
inp, res, pred, R, M, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
with open(inp, 'rb') as fi, open(res, 'rb') as fr, open(pred, 'rb') as fp, open(out + '/sample.tsv', 'w') as fo:
    for t in range(M):
        i = R * (2 * t + 1) // (2 * M)
        fi.seek(28 * i); b = fi.read(28); fr.seek(8 * i); v = fr.read(8); fp.seek(4 * i); p = struct.unpack('<I', fp.read(4))[0]
        open('%s/r_%04d.bin' % (out, t), 'wb').write(b); open('%s/r_%04d.ref' % (out, t), 'wb').write(v)
        c0 = struct.unpack('<7I', b)[3]; fo.write('%d\t%d\t%d\t%d\t%d\t%d\n' % (t, i, c0 & 31, (c0 >> 5) & 31, struct.unpack('<Q', v)[0], p))
PYEOF
  ls "$LOGDIR"/tmp/r_*.bin | xargs -P "$NCPU" -I{} bash -c 'f="{}"; NQ_LOGIC=qmrv timeout "'"$CPU_TIMEOUT"'" "'"$LOGDIR"'/tmp/cpu" "'"$N"'" "$f" "${f%.bin}.out" > "${f%.bin}.log" 2>&1'
  NBAD=0; printf 'sample\trecord\tfid\tstart\tresult\tlook\ttrips\tcount_is_the_gpu_s\n' > "$LOGDIR/sample_trips.tsv"
  while IFS=$'\t' read -r t i fid st v p; do
    b="$LOGDIR/tmp/r_$(printf %04d "$t")"; tr="$(grep -o ' trips=[0-9]*' "$b.log" | head -1 | cut -d= -f2)"; same=yes; cmp -s "$b.out" "$b.ref" || { same=NO; NBAD=$((NBAD+1)); }
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$t" "$i" "$fid" "$st" "$v" "$p" "${tr:-?}" "$same" >> "$LOGDIR/sample_trips.tsv"
  done < "$LOGDIR/tmp/sample.tsv"
  [[ "$NBAD" == "0" ]] && pass "S_sample_counts_are_the_gpu_s ($SAMPLE records, $(( $(date +%s) - T0 )) s)" || fail "S_samples" "$NBAD of $SAMPLE records: the CPU count is not the GPU's (or the run did not finish)"
  FIT="$(python3 - "$LOGDIR/sample_trips.tsv" <<'PYEOF'
import sys, csv, math
rows = [r for r in csv.DictReader(open(sys.argv[1]), delimiter='\t') if r['trips'].isdigit()]
x = [float(r['result']) for r in rows]; y = [float(r['trips']) for r in rows]; n = len(x)
mx, my = sum(x) / n, sum(y) / n; sxx = sum((a - mx) ** 2 for a in x); sxy = sum((a - mx) * (b - my) for a, b in zip(x, y)); syy = sum((b - my) ** 2 for b in y)
b = sxy / sxx; a = my - b * mx; r2 = sxy * sxy / (sxx * syy)
res = sorted(abs(yy - (a + b * xx)) / yy for xx, yy in zip(x, y))
print('%.6g %.6g %.4f %d %.3f %.3f' % (a, b, r2, n, res[n // 2], res[int(n * 0.9)]))
PYEOF
)"
  read -r FA FB FR2 FN FMED F90 <<< "$FIT"
  if [[ -n "${FB:-}" ]] && awk -v a="$FA" -v b="$FB" 'BEGIN{exit !(a > 0 && b > 0)}'; then A="$FA"; B="$FB"; pass "S_fit: trips = $A + $B x result  (r^2 $FR2 over $FN records; a record is off by $FMED in the middle, $F90 at the 90th percent)"
  else info "S_fit" "no usable fit ($FIT): the simulations use A=$A B=$B"; fi
else info "S" "SAMPLE=$SAMPLE: left out; the simulations use A=$A B=$B (470's fit over 25 classes)"; fi

# ---- M: the simulations
T0=$(date +%s); : > "$LOGDIR/tmp/all.txt"
run_sim() {   # K strategy key Q
  "$SIM" sim "$INPUT" "$RESULTS" "$PRED" "$1" "$2" "$3" "$4" "$A" "$B" "$THREADS" "$WARP" "$RMAX" > "$LOGDIR/tmp/sim_$1_$2_$3_$4.txt" 2>> "$LOGDIR/sim_err.log"
  sed "s/^/$1\t$2\t$3\t$4\t/" "$LOGDIR/tmp/sim_$1_$2_$3_$4.txt" >> "$LOGDIR/tmp/all.txt"
  echo "[sim] K=$1 $2 $3 Q=$4: $(tail -1 "$LOGDIR/tmp/sim_$1_$2_$3_$4.txt" | grep -o 'idle_pct=[0-9.]*')"
}
for k in $KSWEEP; do run_sim "$k" asis true 0; done
[[ " $KSWEEP " == *" $RUN_K "* ]] || run_sim "$RUN_K" asis true 0
for s in "sort true 0" "small true 2" "small true 5" "small true 10" "sort cls 0" "small cls 5" "sort clslook 0" "small clslook 5" "sort look 0" "small look 5" "small free 5"; do set -- $s; run_sim "$RUN_K" "$1" "$2" "$3"; done
for k in $KMORE; do for s in "sort true 0" "small true 5" "sort clslook 0" "small clslook 5"; do set -- $s; run_sim "$k" "$1" "$2" "$3"; done; done
python3 - "$LOGDIR/tmp/all.txt" "$RUN_K" "$ACTUAL_MS" "$LOGDIR" "$THREADS" <<'PYEOF'
import sys, collections, statistics as st
src, runk, actual, out, threads = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4], int(sys.argv[5])
tot = {}; ch = collections.defaultdict(list); order = []
for line in open(src):
    p = line.rstrip('\n').split('\t'); key = tuple(p[:4])
    if p[4] == 'chunk': ch[key].append([float(x) for x in p[6:]])        # records trips tq span t95 t_last5
    else:
        d = dict(x.split('=') for x in p[5:]); tot[key] = d; order.append(key)
base = tot[(str(runk), 'asis', 'true', '0')]; scale = actual / float(base['span'])       # ms for one unit
print('[tail-sim] scale: the as-is simulation with K=%d takes the run\'s %.0f ms -> %.1f trips a ms a thread at the full rate, %.2f M trips a ms a GPU' % (runk, actual, 1 / scale, threads / scale / 1e6))
with open(out + '/tail_sim.tsv', 'w') as fo:
    fo.write('K\tstrategy\tkey\tQ\tgpu_hours\tideal_gpu_hours\tidle_pct\tvs_run_pct\ttail_min_median\ttail_min_max\tt95_min_median\n')
    print('%4s %-6s %-8s %3s %10s %8s %9s %12s %12s %12s' % ('K', 'order', 'key', 'Q', 'GPU-hours', 'idle %', 'vs run %', 'tail median', 'tail max', 'below 95 %'))
    for key in order:
        d = tot[key]; c = ch[key]; span = float(d['span']) * scale / 3.6e6; ideal = float(d['ideal']) * scale / 3.6e6
        tails = [(x[3] - x[2]) * scale / 6e4 for x in c]; t95 = [x[4] * scale / 6e4 for x in c]
        row = (key[0], key[1], key[2] if key[1] != 'asis' else '-', key[3], span, ideal, float(d['idle_pct']), 100 * (span * 3.6e6 / actual - 1), st.median(tails), max(tails), st.median(t95))
        fo.write('%s\t%s\t%s\t%s\t%.2f\t%.2f\t%.3f\t%.3f\t%.2f\t%.2f\t%.2f\n' % row)
        print('%4s %-6s %-8s %3s %10.1f %8.2f %9.2f %9.1f min %9.1f min %9.1f min' % (row[0], row[1], row[2], row[3], row[4], row[6], row[7], row[8], row[9], row[10]))
with open(out + '/chunks_asis.tsv', 'w') as fo:
    fo.write('chunk\trecords\ttrips\tsim_kernel_ms\tsim_tail_ms\tsim_below95_ms\tsim_idle_ms\n')
    for i, x in enumerate(ch[(str(runk), 'asis', 'true', '0')]):
        fo.write('%d\t%d\t%.6e\t%.0f\t%.0f\t%.0f\t%.0f\n' % (i, x[0], x[1], x[3] * scale, (x[3] - x[2]) * scale, x[4] * scale, (x[3] - x[1] / threads) * scale))
PYEOF
M_RC=$?; info "M" "$(( $(date +%s) - T0 )) s"
[[ "$M_RC" == "0" && -s "$LOGDIR/tail_sim.tsv" ]] && pass "M_simulations_done ($(( $(wc -l < "$LOGDIR/tail_sim.tsv") - 1 )) of them; A=$A B=$B, $THREADS threads, warps of $WARP, RMAX $RMAX)" || fail "M" "rc=$M_RC ($(tail -1 "$LOGDIR/sim_err.log" 2>/dev/null | cut -c1-160))"
finish
