#!/usr/bin/env bash
# 470_class_count.sh -- N = 26 by class of record, from what 469's run left on disk. No GPU. (For 471: where the time of N = 26 goes.)
#
# WHY. 469's log shows that the 64 chunks of N = 26 ran at 9.1 .. 22.2 million solutions a millisecond; the slow chunks are the
# ones with many records of the function ids 12 .. 27 (no j mark). The log cannot say whether those records have a larger tree
# (more trips a solution) or the same tree and a slower GPU. This script gets the two numbers the log lacks:
#   A  the input and the per-record results of 469's run, read together: records and solutions of every class
#      (function id, start row) in every chunk                                                   -> class_by_chunk.tsv, class_total.tsv
#   B  SAMPLES records of every class (evenly spaced over the class), through the kernel's CPU harness
#      (-DQMRV_STATS -DQMRV_N26=1): the trips of each class. Their counts must be the GPU's (HARD: a free check of 469's results)
#                                                                                                -> class_trips.tsv
# The time of a class on the GPU is then worked out off the machine (the chunks' kernel_ms against what each chunk holds).
#
# Run (where the N = 26 input and 469_g5_26_logs are; NOT while 470_validate.sh is running -- it takes every core):
#   bash 470_class_count.sh 2>&1 | tee 470_class_count_stdout.log        about 15 .. 20 minutes on 8 vCPU; send 470_class_count_<time>.tar.gz
set -u
REV=470; N="${N:-26}"
INPUT="${INPUT:-constellations_N26_7.bin.soa_ref_361.bin.d18only_469.bin.sched394f.bin}"
RUNLOG="${RUNLOG:-469_g5_26_logs/N26}"
RESULTS="${RESULTS:-$RUNLOG/bins/N26_results_per_record.bin}"; EVENTS="${EVENTS:-$RUNLOG/2_chunk_events.tsv}"
CU_SRC="${CU_SRC:-470_kernel_maxd16.cu}"; CU_FLAGS="${CU_FLAGS:--DQMRV_N26=1}"
CHUNKS="${CHUNKS:-64}"; SAMPLES="${SAMPLES:-3}"; MIN_SHARE="${MIN_SHARE:-0.002}"; NCPU="${NCPU:-$(nproc)}"; CPU_TIMEOUT="${CPU_TIMEOUT:-60m}"
TS="$(date +%Y%m%d_%H%M%S)"; LOGDIR="${LOGDIR:-${REV}_class_count_${TS}}"
PASS=0; FAIL=0; FAILED=()
pass() { PASS=$((PASS+1)); echo "OK    $1"; }
fail() { FAIL=$((FAIL+1)); FAILED+=("$1"); echo "FAIL  $1: $2"; }
info() { echo "INFO  $1: $2"; }
finish() { rm -rf "$LOGDIR/tmp"; tar czf "${LOGDIR}.tar.gz" "$LOGDIR" 2>/dev/null && echo "tarball: ${LOGDIR}.tar.gz"; echo; echo "===== ${REV}_class_count summary ====="; echo "OK=$PASS  FAIL=$FAIL"; for c in "${FAILED[@]}"; do echo "  - $c"; done; [[ "$FAIL" -gt 0 ]] && exit 1; exit 0; }

for f in "$INPUT" "$RESULTS" "$CU_SRC"; do [[ -s "$f" ]] && pass "file_present[$f]" || { fail "file_present[$f]" "missing"; exit 1; }; done
REC=$(( $(stat -Lc %s "$INPUT") / 28 ))
[[ $(( $(stat -Lc %s "$RESULTS") / 8 )) -eq "$REC" ]] && pass "results_are_the_input_s ($REC records)" || { fail "results" "$RESULTS has $(( $(stat -Lc %s "$RESULTS") / 8 )) values for $REC records"; exit 1; }
mkdir -p "$LOGDIR/tmp"
[[ -s "$EVENTS" ]] && cp "$EVENTS" "$LOGDIR/chunk_events.tsv" || info "events" "$EVENTS not found (the chunks' times are in 469_g5_26_logs.tar.gz too)"
gcc -O2 -x c -DQMRV_STATS $CU_FLAGS -o "$LOGDIR/tmp/cpu" "$CU_SRC" -lm > "$LOGDIR/gcc.log" 2>&1
[[ -x "$LOGDIR/tmp/cpu" ]] && pass "cpu_harness_built ($CU_FLAGS)" || { fail "gcc" "$(grep -m2 error "$LOGDIR/gcc.log")"; finish; }

# ---- A: two passes over the input and the results
T0=$(date +%s)
python3 - "$INPUT" "$RESULTS" "$REC" "$CHUNKS" "$SAMPLES" "$MIN_SHARE" "$LOGDIR" <<'PYEOF'
import sys, array
inp, res, R, K, M, share, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6]), sys.argv[7]
BLK = 1 << 18
def blocks(lo, hi):                       # records lo .. hi-1: the ctrl0 words, the results, the raw bytes
    with open(inp, 'rb') as fi, open(res, 'rb') as fr:
        fi.seek(28 * lo); fr.seek(8 * lo); done = lo
        while done < hi:
            n = min(BLK, hi - done); b = fi.read(28 * n); a = array.array('I'); a.frombytes(b)
            v = array.array('Q'); v.frombytes(fr.read(8 * n))
            if sys.byteorder != 'little': a.byteswap(); v.byteswap()
            yield done, a[3::7], v, b
            done += n
cnt = [0] * 1024; sm = [0] * 1024; mx = [0] * 1024           # class = ctrl0 & 1023 = function id | start row << 5
with open(out + '/class_by_chunk.tsv', 'w') as fo:
    fo.write('chunk\tfid\tstart\trecords\tsolutions_x_w\n')
    for ch in range(K):
        lo, hi = ch * R // K, (ch + 1) * R // K; c = [0] * 1024; s = [0] * 1024
        for base, ctrl, v, b in blocks(lo, hi):
            for x, y in zip(ctrl, v):
                k = x & 1023; c[k] += 1; s[k] += y
                if y > mx[k]: mx[k] = y
        for k in range(1024):
            if c[k]: fo.write('%d\t%d\t%d\t%d\t%d\n' % (ch, k & 31, k >> 5, c[k], s[k])); cnt[k] += c[k]; sm[k] += s[k]
        print('[class-count] chunk %d / %d' % (ch + 1, K), file=sys.stderr, flush=True)
tot = sum(sm)
with open(out + '/class_total.tsv', 'w') as fo:
    fo.write('fid\tstart\trecords\tshare_of_records\tsolutions_x_w\tshare_of_solutions\tlargest_record\n')
    for k in range(1024):
        if cnt[k]: fo.write('%d\t%d\t%d\t%.5f\t%d\t%.5f\t%d\n' % (k & 31, k >> 5, cnt[k], cnt[k] / R, sm[k], sm[k] / tot, mx[k]))
# pass 2: M records of every class with at least `share` of the records, evenly spaced over the class
want = {}
for k in range(1024):
    if cnt[k] >= share * R and cnt[k] >= M: want[k] = [cnt[k] * (2 * t + 1) // (2 * M) for t in range(M)]
seen = [0] * 1024; got = {k: [] for k in want}; nxt = {k: w[0] for k, w in want.items()}
for base, ctrl, v, b in blocks(0, R):
    i = 0
    for x in ctrl:
        k = x & 1023
        if k in nxt and seen[k] == nxt[k]:
            got[k].append((b[28 * i:28 * i + 28], v[i])); w = want[k]
            if len(got[k]) < len(w): nxt[k] = w[len(got[k])]
            else: del nxt[k]
        seen[k] += 1; i += 1
    if not nxt: break
for k, g in got.items():
    nm = '%s/tmp/s_f%02d_s%02d' % (out, k & 31, k >> 5)
    open(nm + '.bin', 'wb').write(b''.join(r for r, _ in g)); a = array.array('Q', [y for _, y in g])
    if sys.byteorder != 'little': a.byteswap()
    open(nm + '.ref', 'wb').write(a.tobytes())
print('[class-count-done] records=%d total_sum=%d classes=%d sampled_classes=%d sample_records=%d' % (R, tot, sum(1 for x in cnt if x), len(got), sum(len(g) for g in got.values())))
PYEOF
A_RC=$?; info "A" "$(( $(date +%s) - T0 )) s"
[[ "$A_RC" == "0" && -s "$LOGDIR/class_total.tsv" ]] && pass "A_classes_counted ($(awk 'NR>1' "$LOGDIR/class_total.tsv" | wc -l) classes)" || { fail "A" "rc=$A_RC"; finish; }

# ---- B: the samples through the CPU harness, one process a class
T0=$(date +%s)
ls "$LOGDIR"/tmp/s_f*.bin 2>/dev/null | xargs -P "$NCPU" -I{} bash -c 'f="{}"; NQ_LOGIC=qmrv timeout "'"$CPU_TIMEOUT"'" "'"$LOGDIR"'/tmp/cpu" "'"$N"'" "$f" "${f%.bin}.out" > "${f%.bin}.log" 2>&1'
printf 'fid\tstart\tsample_records\tsample_solutions_x_w\tsample_trips\ttrips_per_solution_x_w\tcounts_are_the_gpu_s\n' > "$LOGDIR/class_trips.tsv"
NBAD=0; NS=0
for f in "$LOGDIR"/tmp/s_f*.bin; do
  [[ -s "$f" ]] || continue; b="${f%.bin}"; NS=$((NS+1)); nm="$(basename "$b")"; fid="$((10#${nm:3:2}))"; st="$((10#${nm:7:2}))"
  tr="$(grep -o ' trips=[0-9]*' "$b.log" | head -1 | cut -d= -f2)"; tot="$(grep -o 'total_sum=[0-9]*' "$b.log" | head -1 | cut -d= -f2)"
  same=yes; cmp -s "$b.out" "$b.ref" || { same=NO; NBAD=$((NBAD+1)); }
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$fid" "$st" "$(( $(stat -c %s "$f") / 28 ))" "${tot:-?}" "${tr:-?}" "$(awk -v t="${tr:-0}" -v s="${tot:-0}" 'BEGIN{ if (s+0 > 0) printf "%.3f", t/s; else print "-" }')" "$same" >> "$LOGDIR/class_trips.tsv"
  grep -E '^\[qmrv-stats\]' "$b.log" | sed "s/^/$nm /" >> "$LOGDIR/class_stats.txt"
done
info "B" "$(( $(date +%s) - T0 )) s"
[[ "$NS" -ge 1 && "$NBAD" == "0" ]] && pass "B_sample_counts_are_the_gpu_s ($NS classes, $SAMPLES records each: the CPU harness == 469's per-record results)" || fail "B_samples" "$NBAD of $NS classes have a record whose CPU count is not the GPU's (or a run did not finish)"
awk -F'\t' '{printf "%4s %6s %15s %22s %14s %24s  %s\n", $1, $2, $3, $4, $5, $6, $7}' "$LOGDIR/class_trips.tsv" | head -80
finish
