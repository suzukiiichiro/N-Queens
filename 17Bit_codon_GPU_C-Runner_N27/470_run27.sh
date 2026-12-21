#!/usr/bin/env bash
# 470_run27.sh -- N = 27 in chunks: one input, K chunks, any number of GPUs and machines, stops and resumes at chunk borders.
#   469_run26.sh (r3) with N = 27's defaults; the way it works is not changed. N = 26 runs with it too:
#     N=26 INPUT=<the N=26 input> CHUNKS=64 ORACLE=22317699616364044 CU_BIN=./470_kernel_n26 bash 470_run27.sh
#   NOT in 470: an order of the records that shortens the tail at the end of each chunk (about 2.5 % of N = 26's GPU time; a tail
#   lasts as long as one large record, whatever the chunk's size, so MORE chunks mean MORE tail). 471 looks at it; until then the
#   default is 128 chunks (about 29 h a chunk on one A10G, the longest about 44 h) and 120 h for a chunk.
#
# HOW. The shared-queue kernel keeps one u64 a RECORD (its count x w); the GPU program writes them to the file NQ_REC_OUT names.
# (Its <out> argument is another thing: the per-record values folded into stride slots, slot i % stride -- the old grid-stride
# format, the "results.bin" whose sha the validations compare. r2: the first version of this script took <out> for the
# per-record file; 469's validation on NQ_CRunner2 showed it.)
# So the input is cut into K runs of records in file order, each chunk is an ordinary run of ./470_kernel_n27 on its own small
# input file with NQ_REC_OUT set, and the chunks' per-record files, put end to end in chunk order, are the single run's per-record
# results byte for byte; folded by i % stride they give the single run's results.bin; the total is the sum of the chunk totals.
# (421's driver summed per-THREAD results and had to cut at multiples of the stride; none of that is left.)
#   - A chunk file is cut from the input just before its run and removed after it: no extra disk beyond one chunk a GPU.
#   - A chunk is DONE when its log has "[gpu-run-done]" and its per-record file is records x 8 bytes. A run started again with the
#     same LOGDIR (or RESUME=1) skips the chunks that are done: a stop costs at most the chunk in flight on each GPU.
#   - GPUs of this machine take chunks from a queue (mkdir lock), each pinned with CUDA_VISIBLE_DEVICES.
#   - WORKER_ID=i WORKER_TOTAL=W: this machine owns chunk k iff k % W == i. Every machine cuts the same input the same way; nothing
#     is shared at run time. Collect every machine's <logdir>/bins/part*_results.bin, 3_part*.log and 2_chunk_events*.tsv into one
#     directory, then SUM_ONLY=1 LOGDIR=<dir> RECORDS=<n> bash 470_run27.sh  (no GPU, no input needed).
#   - The bill is GPU-hours x unit price: more GPUs or machines shorten the wall clock, not the total.
#
# DEFAULTS: N=27, the input of 470_build_input27.sh, 128 chunks (about 29 h a chunk on one A10G if the whole is 3,727 h), every GPU
#   of the machine, ORACLE 234,907,967,154,122,528 (HARD at the end: the sum of the chunk totals, and the sum over the results).
#
# USAGE (inside screen; Ctrl+A then D to detach)
#   set -o pipefail; bash 470_run27.sh 2>&1 | tee 470_run27_stdout.log            # all chunks, every GPU here
#   RESUME=1 bash 470_run27.sh 2>&1 | tee -a 470_run27_stdout.log                 # go on after a stop (newest directory)
#   WORKER_ID=1 WORKER_TOTAL=4 bash 470_run27.sh                                  # machine 1 of 4
#   SUM_ONLY=1 LOGDIR=<collected> RECORDS=<n> bash 470_run27.sh                   # check and join the collected parts
#   STOP: touch <logdir>/STOP  -- every GPU finishes its chunk and takes no new one.
#   N=22 INPUT=<sched22> CHUNKS=4 ORACLE=2691008701644 REF_SHA=756cffdf CU_BIN=./470_kernel_n27 bash 470_run27.sh     # what 470_validate.sh does
set -u
REV="470"
N="${N:-27}"
INPUT="${INPUT:-constellations_N27_7.bin.soa_ref_361.bin.d19only_470.bin.sched394f.bin}"
CHUNKS="${CHUNKS:-128}"
GPUS="${GPUS:-auto}"
ORACLE="${ORACLE:-234907967154122528}"
CU_BIN="${CU_BIN:-./470_kernel_n27}"
BLOCK="${BLOCK:-64}"; MB="${MB:-1120}"; HMB="${HMB:-128}"
REF_SHA="${REF_SHA:-}"                      # first hex digits of the single run's results.bin (the folded one), when one is known (HARD when given)
STRIDE=$((BLOCK*MB))
CHUNK_TIMEOUT="${CHUNK_TIMEOUT:-120h}"
CLK_INTERVAL="${CLK_INTERVAL:-5}"
WORKER_ID="${WORKER_ID:-0}"; WORKER_TOTAL="${WORKER_TOTAL:-1}"
SUM_ONLY="${SUM_ONLY:-0}"; RESUME="${RESUME:-0}"
KK="$(printf %03d "$CHUNKS")"
TS="$(date +%Y%m%d_%H%M%S)"
if [[ -z "${LOGDIR:-}" && "$RESUME" == "1" ]]; then LOGDIR="$(ls -dt "${REV}_run_N${N}_x${KK}_"*/ 2>/dev/null | head -1)"; LOGDIR="${LOGDIR%/}"; fi
LOGDIR="${LOGDIR:-${REV}_run_N${N}_x${KK}_${TS}}"
WTAG=""; [[ "$WORKER_TOTAL" != "1" ]] && WTAG="_w${WORKER_ID}of${WORKER_TOTAL}"
case "$N" in 27) WANT_ROWS=20;; 26) WANT_ROWS=19;; *) WANT_ROWS="";; esac
[[ "$N" == "26" && "$CU_BIN" == "./470_kernel_n27" ]] && CU_BIN="./470_kernel_n26"      # N = 26 keeps the binary its results were made with

PASS=0; FAIL=0; declare -a FAILED_CHECKS=()
pass() { PASS=$((PASS+1)); echo "OK    $1"; }
fail() { FAIL=$((FAIL+1)); FAILED_CHECKS+=("$1"); echo "FAIL  $1: $2"; }
info() { echo "INFO  $1: $2"; }
now() { date -Is; }
hms() { awk -v k="${1:-0}" 'BEGIN{printf "%d:%02d:%02d", int(k/3600000), int(k/60000)%60, int(k/1000)%60}'; }
summary_exit() { echo; echo "===== ${REV}_run N=$N x$CHUNKS${WTAG} summary ====="; echo "OK=$PASS  FAIL=$FAIL"; for c in "${FAILED_CHECKS[@]}"; do echo "  - $c"; done; [[ "$FAIL" -gt 0 ]] && exit 1; exit 0; }
own() { (( $1 % WORKER_TOTAL == WORKER_ID )); }

# ---- the plan: chunk k is records [k*R/K, (k+1)*R/K) of the input (integer division), the same on every machine
if [[ -s "$INPUT" ]]; then
  SZ="$(stat -Lc %s "$INPUT")"
  [[ $(( SZ % 28 )) -eq 0 ]] && pass "input_present ($INPUT, $(( SZ / 28 )) records)" || { fail "input" "$INPUT is not a multiple of 28 B"; summary_exit; }
  [[ -n "${RECORDS:-}" && "$RECORDS" != "$(( SZ / 28 ))" ]] && { fail "records" "RECORDS=$RECORDS but the input has $(( SZ / 28 ))"; summary_exit; }
  RECORDS=$(( SZ / 28 ))
elif [[ "$SUM_ONLY" == "1" && -n "${RECORDS:-}" ]]; then info "input" "absent; the plan from RECORDS=$RECORDS"
else fail "input" "$INPUT missing (SUM_ONLY=1 takes RECORDS=<n> instead)"; summary_exit; fi
[[ "$CHUNKS" -ge 1 && "$CHUNKS" -le 999 && "$CHUNKS" -le "$RECORDS" ]] && pass "chunks_${CHUNKS}" || { fail "chunks" "CHUNKS=$CHUNKS must be 1 .. min(999, records)"; summary_exit; }
[[ "$WORKER_TOTAL" -ge 1 && "$WORKER_ID" -ge 0 && "$WORKER_ID" -lt "$WORKER_TOTAL" ]] && pass "worker_${WORKER_ID}_of_${WORKER_TOTAL}" || { fail "worker" "WORKER_ID=$WORKER_ID must be 0..$((WORKER_TOTAL-1))"; summary_exit; }
off_of() { echo $(( $1 * RECORDS / CHUNKS )); }
cnt_of() { echo $(( ($1 + 1) * RECORDS / CHUNKS - $1 * RECORDS / CHUNKS )); }
OWN_N=0; for ((k=0;k<CHUNKS;k++)); do own "$k" && OWN_N=$((OWN_N+1)); done
part_in()  { printf '%s/tmp/part%03d.bin' "$LOGDIR" "$1"; }
part_log() { printf '%s/3_part%03d.log' "$LOGDIR" "$1"; }
part_res() { printf '%s/bins/part%03d_results.bin' "$LOGDIR" "$1"; }
chunk_done() { [[ -f "$(part_res "$1")" && "$(stat -c %s "$(part_res "$1")" 2>/dev/null || echo 0)" -eq $(( $(cnt_of "$1") * 8 )) ]] && grep -q '\[gpu-run-done\]' "$(part_log "$1")" 2>/dev/null; }
log_field() { grep -o "$2=[0-9.]*" "$1" 2>/dev/null | head -1 | cut -d= -f2; }

if [[ "$SUM_ONLY" == "1" ]]; then
  [[ -d "$LOGDIR/bins" ]] && pass "sum_only_logdir[$LOGDIR]" || { fail "sum_only" "LOGDIR=$LOGDIR has no bins/ (collect the part results there first)"; summary_exit; }
  RUN_START="$(now)"; RUN_END="$RUN_START"; WALL_S=0; GPUS=0
else
  [[ "$OWN_N" -ge 1 ]] && pass "own_chunks_${OWN_N}_of_${CHUNKS}" || { fail "own_chunks" "worker $WORKER_ID of $WORKER_TOTAL owns no chunk with CHUNKS=$CHUNKS"; summary_exit; }
  [[ -x "$CU_BIN" ]] && pass "cu_binary_present[$CU_BIN]" || { fail "cu_binary" "$CU_BIN missing (470_validate.sh builds it)"; summary_exit; }
  NGPU="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU')"
  [[ "$GPUS" == "auto" ]] && GPUS="$NGPU"
  [[ "$GPUS" -ge 1 && "$GPUS" -le "$NGPU" ]] && pass "gpus_${GPUS}_of_${NGPU}" || { fail "gpus" "GPUS=$GPUS but nvidia-smi lists $NGPU"; summary_exit; }
  apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr -d ' ')"
  [[ -z "$apps" ]] && pass "gpu_empty_before" || { fail "gpu_empty_before" "compute process(es) present: $apps"; summary_exit; }
  NEED_MB=$(( (RECORDS / CHUNKS + 1) * 36 * GPUS / 1000000 + 200 + RECORDS * 16 / 1000000 ))
  FREE_MB="$(df -BM . | awk 'NR==2{gsub("M","",$4); print $4}')"
  [[ "${FREE_MB:-0}" -ge "$NEED_MB" ]] && pass "disk_free_${FREE_MB}M (needs about ${NEED_MB} MB: one chunk a GPU, and the results)" || { fail "disk" "only ${FREE_MB} MB free, about ${NEED_MB} MB needed"; summary_exit; }
  mkdir -p "$LOGDIR/bins" "$LOGDIR/lock" "$LOGDIR/tmp"; rm -rf "$LOGDIR"/lock/* "$LOGDIR"/tmp/*; pass "logdir[$LOGDIR] (the same directory again = resume)"
  if [[ -f "$LOGDIR/1_plan.txt" ]]; then
    [[ "$(cat "$LOGDIR/1_plan.txt")" == "N=$N records=$RECORDS chunks=$CHUNKS" ]] && pass "plan_is_the_directory_s ($(cat "$LOGDIR/1_plan.txt"))" || { fail "plan" "this directory was started with '$(cat "$LOGDIR/1_plan.txt")', now N=$N records=$RECORDS chunks=$CHUNKS"; summary_exit; }
  else echo "N=$N records=$RECORDS chunks=$CHUNKS" > "$LOGDIR/1_plan.txt"; fi
  { echo "=== $REV run env (pre) $(now) N=$N INPUT=$INPUT CHUNKS=$CHUNKS GPUS=$GPUS WORKER=$WORKER_ID/$WORKER_TOTAL ==="; uname -a; nvidia-smi 2>&1; df -h . 2>&1; free -g 2>&1; sha256sum "$CU_BIN"; } > "$LOGDIR/00_env_pre${WTAG}_${TS}.txt" 2>&1
  PRE_DONE=0; for ((k=0;k<CHUNKS;k++)); do own "$k" && chunk_done "$k" && PRE_DONE=$((PRE_DONE+1)); done
  info "resume" "$PRE_DONE of $OWN_N own chunks already done in $LOGDIR"
  rm -f "$LOGDIR/STOP"

  declare -a CLKPIDS=()
  for ((g=0;g<GPUS;g++)); do
    f="$LOGDIR/clk${WTAG}_gpu${g}.tsv"; [[ -f "$f" ]] || echo "time,sm_mhz,mem_mhz,power_w,temp_c,util_pct" > "$f"
    ( while true; do nvidia-smi -i "$g" --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader,nounits 2>/dev/null; sleep "$CLK_INTERVAL"; done ) >> "$f" 2>/dev/null & CLKPIDS+=($!)
  done
  cleanup() { for p in "${CLKPIDS[@]}"; do kill "$p" 2>/dev/null; done; }
  trap cleanup EXIT

  EVENTS="$LOGDIR/2_chunk_events${WTAG}.tsv"; [[ -f "$EVENTS" ]] || printf 'chunk\tgpu\tstart\tend\trc\tkernel_ms\ttotal_sum\trecords\n' > "$EVENTS"
  progress() {   # records done / own records, the kernel time so far, and what is left at that rate
    local k d=0 a=0 ms=0 v
    for ((k=0;k<CHUNKS;k++)); do own "$k" || continue; a=$(( a + $(cnt_of "$k") )); if chunk_done "$k"; then d=$(( d + $(cnt_of "$k") )); v="$(log_field "$(part_log "$k")" kernel_ms)"; ms="$(awk -v a="$ms" -v b="${v:-0}" 'BEGIN{printf "%.0f", a+b}')"; fi; done
    awk -v d="$d" -v a="$a" -v ms="$ms" -v g="$GPUS" 'BEGIN{ if (d==0) exit; left=ms*(a-d)/d; printf "[progress] records %d / %d (%.1f%%)  kernel time so far %.1f h  left about %.1f GPU-h = %.1f h on %d GPU(s), by records\n", d, a, 100*d/a, ms/3.6e6, left/3.6e6, left/3.6e6/g, g }'
  }
  worker() {
    local g="$1" k
    for ((k=0;k<CHUNKS;k++)); do
      own "$k" || continue
      [[ -f "$LOGDIR/STOP" ]] && { echo "[stop] gpu=$g: $LOGDIR/STOP is there, no new chunk"; return; }
      mkdir "$LOGDIR/lock/$k" 2>/dev/null || continue
      if chunk_done "$k"; then continue; fi
      local in off cnt start rc kms tot; in="$(part_in "$k")"; off="$(off_of "$k")"; cnt="$(cnt_of "$k")"
      tail -c "+$(( off * 28 + 1 ))" "$INPUT" | head -c "$(( cnt * 28 ))" > "$in"
      [[ "$(stat -c %s "$in")" -eq $(( cnt * 28 )) ]] || { echo "[chunk-error] chunk=$k: the cut has $(stat -c %s "$in") bytes for $(( cnt * 28 ))"; rm -f "$in"; continue; }
      start="$(now)"; echo "[chunk-start] $start chunk=$k gpu=$g records=$cnt (from record $off)"
      rm -f "$(part_res "$k")"
      env NQ_REC_OUT="$(part_res "$k")" CUDA_VISIBLE_DEVICES="$g" NQ_MAX_BLOCKS="$MB" NQ_BLOCK="$BLOCK" NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB="$HMB" \
        timeout --signal=TERM --kill-after=60s "$CHUNK_TIMEOUT" "$CU_BIN" "$N" "$in" "$in.fold" > "$(part_log "$k")" 2>&1; rc=$?
      rm -f "$in" "$in.fold"
      kms="$(log_field "$(part_log "$k")" kernel_ms)"; tot="$(log_field "$(part_log "$k")" total_sum)"
      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$k" "$g" "$start" "$(now)" "$rc" "${kms:-?}" "${tot:-?}" "$cnt" >> "$EVENTS"
      echo "[chunk-done] $(now) chunk=$k gpu=$g rc=$rc kernel_ms=${kms:-?} ($(hms "${kms:-0}")) total_sum=${tot:-?}"
      progress
    done
  }
  RUN_START="$(now)"; T_RUN0=$(date +%s)
  info "run_start" "$RUN_START  N=$N chunks=$CHUNKS own=$OWN_N gpus=$GPUS ${BLOCK}x${MB} binary=$CU_BIN timeout/chunk=$CHUNK_TIMEOUT"
  declare -a WPIDS=()
  for ((g=0;g<GPUS;g++)); do worker "$g" & WPIDS+=($!); sleep 2; done
  for p in "${WPIDS[@]}"; do wait "$p"; done
  cleanup; trap - EXIT
  WALL_S=$(( $(date +%s)-T_RUN0 )); RUN_END="$(now)"
  echo "$WALL_S" >> "$LOGDIR/2_wall${WTAG}.txt"      # r3: one line a start of this script, so that a resumed run still knows its whole wall clock
  WALL_S="$(awk '{s+=$1} END{print s+0}' "$LOGDIR/2_wall${WTAG}.txt")"
  info "run_end" "$RUN_END wall=${WALL_S}s ($(hms $(( WALL_S * 1000 )))) over $(wc -l < "$LOGDIR/2_wall${WTAG}.txt") start(s) of this script"
  apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr -d ' ')"; [[ -z "$apps" ]] && pass "gpu_residue_none" || fail "gpu_residue" "$apps"
fi

# ---- per-chunk checks (every chunk present in $LOGDIR, whoever ran it)
ALL_PRESENT=1; OWN_DONE=1; NPRESENT=0; BAD=0; declare -a PARTS=()
for ((k=0;k<CHUNKS;k++)); do
  lg="$(part_log "$k")"
  if chunk_done "$k"; then PARTS+=("$(part_res "$k")"); NPRESENT=$((NPRESENT+1))
  else ALL_PRESENT=0; if [[ "$SUM_ONLY" != "1" ]] && own "$k"; then OWN_DONE=0; [[ -f "$LOGDIR/STOP" ]] || fail "chunk_${k}_incomplete" "$(tail -1 "$lg" 2>/dev/null | cut -c1-120)"; fi; continue; fi
  grep -q "\[gpu-config\] BLOCK=$BLOCK MAX_BLOCKS=$MB " "$lg" || { BAD=1; fail "chunk_${k}_config" "$(grep -o '\[gpu-config\].*' "$lg" | head -1 | cut -c1-100)"; }
  grep -q "\[gpu-logic\].*logic=qmrv" "$lg" || { BAD=1; fail "chunk_${k}_logic" "$(grep -o '\[gpu-logic\].*' "$lg" | head -1 | cut -c1-100)"; }
  [[ -z "$WANT_ROWS" ]] || grep -q "\[gpu-logic\].*mrv_rows=$WANT_ROWS " "$lg" || { BAD=1; fail "chunk_${k}_rows" "the logic line lacks mrv_rows=$WANT_ROWS"; }
  got="$(grep -o 'records=[0-9]*' "$lg" | head -1 | cut -d= -f2)"
  [[ "$got" == "$(cnt_of "$k")" ]] || { BAD=1; fail "chunk_${k}_records" "records=$got != plan $(cnt_of "$k")"; }
done
if [[ "$SUM_ONLY" != "1" ]]; then
  if [[ "$OWN_DONE" == "1" ]]; then pass "own_${OWN_N}_chunks_done"
  else info "resume_hint" "stopped or incomplete: run again with RESUME=1 (or LOGDIR=$LOGDIR) to finish the missing chunks"; [[ "$ALL_PRESENT" == "1" ]] || { progress; summary_exit; }; fi
fi
if [[ "$ALL_PRESENT" != "1" ]]; then
  if [[ "$SUM_ONLY" == "1" ]]; then fail "sum_only_incomplete" "$NPRESENT of $CHUNKS chunks present in $LOGDIR"; summary_exit; fi
  info "partial" "$NPRESENT of $CHUNKS chunks present here (worker $WORKER_ID of $WORKER_TOTAL). Collect every machine's bins/part*_results.bin, 3_part*.log and 2_chunk_events*.tsv into one directory, then: SUM_ONLY=1 LOGDIR=<dir> RECORDS=$RECORDS bash $0"
  summary_exit
fi
pass "all_${CHUNKS}_chunks_present"
[[ "$BAD" == "0" ]] && pass "chunk_logs: ${BLOCK}x${MB}, qmrv${WANT_ROWS:+, $WANT_ROWS rows}, the plan's records"

# ---- the whole: the chunks' per-record files end to end; folded by i % stride = the single run's results.bin; two totals against the oracle
OUT="$LOGDIR/bins/N${N}_results_per_record.bin"; FOLD="$LOGDIR/bins/N${N}_results.bin"
cat "${PARTS[@]}" > "$OUT"
[[ "$(stat -c %s "$OUT")" -eq $(( RECORDS * 8 )) ]] && pass "results_joined ($OUT, $RECORDS x 8 B)" || fail "results_joined" "$(stat -c %s "$OUT") bytes for $(( RECORDS * 8 ))"
python3 -c 'import sys, array
src, dst, stride = sys.argv[1], sys.argv[2], int(sys.argv[3])
acc = [0] * stride
with open(src, "rb") as f:
    while True:
        b = f.read(stride * 8)
        if not b: break
        a = array.array("Q"); a.frombytes(b)
        if sys.byteorder != "little": a.byteswap()
        if len(a) == stride: acc = [x + y for x, y in zip(acc, a)]
        else:
            for i in range(len(a)): acc[i] += a[i]
out = array.array("Q", [x & 0xFFFFFFFFFFFFFFFF for x in acc])
if sys.byteorder != "little": out.byteswap()
with open(dst, "wb") as g: out.tofile(g)' "$OUT" "$FOLD" "$STRIDE"
[[ "$(stat -c %s "$FOLD" 2>/dev/null || echo 0)" -eq $(( STRIDE * 8 )) ]] && pass "results_folded ($FOLD, stride $STRIDE: the format of a single run's results.bin)" || fail "results_folded" "$FOLD is not $STRIDE x 8 B"
TOT_LOG="$(for ((k=0;k<CHUNKS;k++)); do log_field "$(part_log "$k")" total_sum; done | python3 -c 'import sys; print(sum(int(x) for x in sys.stdin.read().split()))')"
TOT_BIN="$(python3 -c 'import sys, array
t = 0
with open(sys.argv[1], "rb") as f:
    while True:
        b = f.read(8 << 20)
        if not b: break
        a = array.array("Q"); a.frombytes(b)
        if sys.byteorder != "little": a.byteswap()
        t += sum(a)
print(t)' "$OUT")"
SHA="$(sha256sum "$FOLD" | cut -c1-16)"; SHA_REC="$(sha256sum "$OUT" | cut -c1-16)"
[[ "$TOT_LOG" == "$ORACLE" ]] && pass "oracle_MATCH (the sum of the chunk totals) total_sum=$TOT_LOG" || fail "oracle_chunk_totals" "total_sum=${TOT_LOG:-?} expected $ORACLE"
[[ "$TOT_BIN" == "$ORACLE" ]] && pass "oracle_MATCH (the sum over the joined results) total_sum=$TOT_BIN" || fail "oracle_results" "total_sum=${TOT_BIN:-?} expected $ORACLE"
info "results_sha" "$SHA ($FOLD)   per-record: $SHA_REC ($OUT)"
if [[ -n "$REF_SHA" ]]; then [[ "${SHA:0:${#REF_SHA}}" == "$REF_SHA" ]] && pass "results_are_the_single_run_s (sha $REF_SHA)" || fail "results_vs_single_run" "sha $SHA, the single run's is $REF_SHA"; fi

# ---- timing (information)
read -r KSUM KMIN KMAX KN < <(cat "$LOGDIR"/2_chunk_events*.tsv 2>/dev/null | awk -F'\t' '$1!="chunk" && $5=="0" && $6+0>0 {v[$1]=$6} END{for(k in v){s+=v[k]; n++; if(min==""||v[k]<min)min=v[k]; if(v[k]>max)max=v[k]} printf "%.1f %.1f %.1f %d\n", s, min, max, n}')
for f in "$LOGDIR"/clk*_gpu*.tsv; do [[ -f "$f" ]] || continue
  read -r SMM SMN TM PW < <(awk -F, 'NR>1 && $2+0>0 && $6+0>50 && $4+0>150 {s+=$2; n++; p+=$4; if(min==""||$2<min)min=$2; if($5>t)t=$5} END{if(n) printf "%.1f %d %d %.0f\n", s/n, min, t, p/n; else print "? ? ? ?"}' "$f")
  info "$(basename "$f" .tsv)" "sm_mean=$SMM sm_min=$SMN temp_max=${TM}C power_mean=${PW}W (loaded samples)"
done
info "TIMING" "sum_kernel_ms=$KSUM ($(hms "$KSUM")) chunks=$KN shortest=$KMIN longest=$KMAX wall_s=$WALL_S"
[[ "$KN" == "$CHUNKS" ]] || info "TIMING_note" "kernel_ms known for $KN of $CHUNKS chunks (the events files of the other machines not collected?)"
printf 'N\tchunks\tgpus\trecords\tsum_kernel_ms\tmin_chunk_ms\tmax_chunk_ms\twall_s\ttotal_sum\toracle\tresults_sha\tstart\tend\n%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
  "$N" "$CHUNKS" "$GPUS" "$RECORDS" "$KSUM" "$KMIN" "$KMAX" "$WALL_S" "${TOT_LOG:-?}" "$ORACLE" "$SHA / per-record $SHA_REC" "$RUN_START" "$RUN_END" > "$LOGDIR/${REV}_run_results.tsv"
[[ "$SUM_ONLY" == "1" ]] || { echo "=== $REV run env (post) $(now) ==="; nvidia-smi 2>&1; } > "$LOGDIR/99_env_post${WTAG}.txt" 2>&1
TARBALL="${LOGDIR}_logs.tar.gz"; tar czf "$TARBALL" --exclude='bins' --exclude='tmp' --exclude='lock' "$LOGDIR" 2>/dev/null && pass "tarball_created[$TARBALL] (logs only; the results stay in $LOGDIR/bins)" || info "tarball_created" "tar failed"
summary_exit
