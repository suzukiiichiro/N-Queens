#!/usr/bin/env bash
# 471_run27.sh -- N = 27 with ONE launch a GPU, the results saved on the way, and a stop / a restart at any time.
#   470_run27.sh with three changes; the checks at the end (the join, the fold, the two totals against the oracle) are 470's.
#
# WHY. A launch loses about 16 minutes at its end whatever its size (N = 26; 471_tail_sim.sh: the replay of the queue matched the
#   measured tails, r = 0.97). 64 chunks lost 3.7 % of N = 26; N = 27 in 128 chunks would lose about 5 %. What is known about a
#   record before the run removes a third of that; fewer launches remove it. So the default is now ONE chunk a GPU.
#   A chunk was also the unit of a stop: with one chunk a GPU a stop would cost everything. Hence:
#
# WHAT IS NEW
#   1. CHUNKS=auto (default) = GPUs of this machine x WORKER_TOTAL: one launch a GPU. CHUNKS=<k> still works (N = 26's 64, ...).
#      CHUNKS=1 runs the input file itself (no cut, no copy).
#   2. SNAPSHOTS. ./471_kernel_* writes the per-record results to <logdir>/bins/partKKK_snap.bin every SNAP_SEC seconds (default
#      1800) while the kernel runs (NQ_SNAP_OUT / NQ_SNAP_SEC; a record that is not finished is 0 in the file). SNAP_SEC=0: none.
#   3. A RESTART goes on from the snapshot: a chunk that is not done and has a snapshot is started with NQ_SNAP_IN -- the records
#      the snapshot has are not run again. What a stop costs: the records in flight (and, after a crash or a power cut, the time
#      since the last snapshot). The program refuses a snapshot of another input (the note beside it holds the input's hash).
#      STOP: touch <logdir>/STOP -- the script sends SIGTERM to every running kernel; each takes one more snapshot and ends with
#      return code 5. Ctrl+C does the same. Then: RESUME=1 bash 471_run27.sh (or LOGDIR=<the directory>).
#   The logs of the earlier starts of a chunk are kept (3_partKKK.try<n>.log); a chunk's kernel time is the sum over its starts.
#
# HOW (as before). The shared-queue kernel keeps one u64 a RECORD; NQ_REC_OUT names the file. The input is cut into K runs of
#   records in file order; the chunks' per-record files, end to end in chunk order, are the single run's per-record results byte
#   for byte; folded by i % stride they give the single run's results.bin; the total is the sum of the chunk totals.
#   - A chunk is DONE when its log has "[gpu-run-done]" and its per-record file is records x 8 bytes.
#   - GPUs of this machine take chunks from a queue (mkdir lock), each pinned with CUDA_VISIBLE_DEVICES.
#   - WORKER_ID=i WORKER_TOTAL=W: this machine owns chunk k iff k % W == i. Every machine cuts the same input the same way; nothing
#     is shared at run time. Collect every machine's <logdir>/bins/part*_results.bin, 3_part*.log and 2_chunk_events*.tsv into one
#     directory, then SUM_ONLY=1 CHUNKS=<k> LOGDIR=<dir> RECORDS=<n> bash 471_run27.sh  (no GPU, no input needed).
#   - The bill is GPU-hours x unit price: more GPUs or machines shorten the wall clock, not the total.
#
# DEFAULTS: N=27, the input of 470_build_input27.sh, one chunk a GPU, a snapshot every 30 minutes, ./471_kernel_n27,
#   ORACLE 234,907,967,154,122,528 (HARD at the end: the sum of the chunk totals, and the sum over the results).
#   N = 26:  N=26 INPUT=<the N=26 input> ORACLE=22317699616364044 bash 471_run27.sh     (./471_kernel_n26 is taken by itself)
#
# USAGE (inside screen; Ctrl+A then D to detach)
#   set -o pipefail; bash 471_run27.sh 2>&1 | tee 471_run27_stdout.log            # every GPU here, one launch each
#   RESUME=1 bash 471_run27.sh 2>&1 | tee -a 471_run27_stdout.log                 # go on after a stop (newest directory)
#   WORKER_ID=1 WORKER_TOTAL=3 bash 471_run27.sh                                  # machine 1 of 3
#   SUM_ONLY=1 CHUNKS=<k> LOGDIR=<collected> RECORDS=<n> bash 471_run27.sh        # check and join the collected parts
set -u
REV="471"
N="${N:-27}"
INPUT="${INPUT:-constellations_N27_7.bin.soa_ref_361.bin.d19only_470.bin.sched394f.bin}"
CHUNKS="${CHUNKS:-auto}"                    # auto = GPUs of this machine x WORKER_TOTAL: one launch a GPU
SNAP_SEC="${SNAP_SEC:-1800}"                # seconds between two snapshots of a running chunk; 0 = no snapshots (470's way)
SNAP_TEST_MB="${SNAP_TEST_MB:-}"            # a test's switch (NQ_SNAP_TEST_MB)
POLL_SEC="${POLL_SEC:-5}"                   # how often a running chunk is looked at (STOP, the time limit, a new snapshot)
GPUS="${GPUS:-auto}"
ORACLE="${ORACLE:-234907967154122528}"
CU_BIN="${CU_BIN:-./471_kernel_n27}"
BLOCK="${BLOCK:-64}"; MB="${MB:-1120}"; HMB="${HMB:-128}"
REF_SHA="${REF_SHA:-}"                      # first hex digits of the single run's results.bin (the folded one), when one is known (HARD when given)
STRIDE=$((BLOCK*MB))
CHUNK_LIMIT_H="${CHUNK_LIMIT_H:-0}"          # hours after which a running chunk is stopped as if by STOP (0 = no limit)
CLK_INTERVAL="${CLK_INTERVAL:-5}"
WORKER_ID="${WORKER_ID:-0}"; WORKER_TOTAL="${WORKER_TOTAL:-1}"
SUM_ONLY="${SUM_ONLY:-0}"; RESUME="${RESUME:-0}"
if [[ "$CHUNKS" == "auto" ]]; then
  if [[ "${SUM_ONLY}" == "1" ]]; then echo "FAIL  chunks: SUM_ONLY=1 needs CHUNKS=<k> (the number the run was made with: see 1_plan.txt)"; exit 1; fi
  NG0="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU')"; G0="${GPUS:-auto}"; [[ "$G0" == "auto" ]] && G0="$NG0"
  [[ "$G0" =~ ^[0-9]+$ && "$G0" -ge 1 ]] || { echo "FAIL  chunks: CHUNKS=auto needs the GPU count, and nvidia-smi lists none"; exit 1; }
  CHUNKS=$(( G0 * ${WORKER_TOTAL:-1} ))
fi
KK="$(printf %03d "$CHUNKS")"
TS="$(date +%Y%m%d_%H%M%S)"
if [[ -z "${LOGDIR:-}" && "$RESUME" == "1" ]]; then LOGDIR="$(ls -dt "${REV}_run_N${N}_x${KK}_"*/ 2>/dev/null | head -1)"; LOGDIR="${LOGDIR%/}"; fi
LOGDIR="${LOGDIR:-${REV}_run_N${N}_x${KK}_${TS}}"
WTAG=""; [[ "$WORKER_TOTAL" != "1" ]] && WTAG="_w${WORKER_ID}of${WORKER_TOTAL}"
case "$N" in 27) WANT_ROWS=20;; 26) WANT_ROWS=19;; *) WANT_ROWS="";; esac
[[ "$N" == "26" && "$CU_BIN" == "./471_kernel_n27" ]] && CU_BIN="./471_kernel_n26"      # N = 26 keeps the binary its results were made with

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
part_snap() { printf '%s/bins/part%03d_snap.bin' "$LOGDIR" "$1"; }
# the kernel time of a chunk's EARLIER starts (ms): each kept log's stop time, or its last snapshot's time when it ended without one
prior_ms() { local f t s=0; for f in "$(part_log "$1" | sed 's/\.log$//')".try*.log; do [[ -f "$f" ]] || continue
    t="$(grep -o '\[gpu-snap-stop\].* at_s=[0-9.]*' "$f" | tail -1 | grep -o 'at_s=[0-9.]*' | cut -d= -f2)"
    [[ -n "$t" ]] || t="$(grep -o '^\[gpu-snap\] n=[0-9]* at_s=[0-9.]*' "$f" | tail -1 | grep -o 'at_s=[0-9.]*' | cut -d= -f2)"
    s="$(awk -v a="$s" -v b="${t:-0}" 'BEGIN{printf "%.0f", a + b * 1000}')"; done; echo "$s"; }
chunk_done() { [[ -f "$(part_res "$1")" && "$(stat -c %s "$(part_res "$1")" 2>/dev/null || echo 0)" -eq $(( $(cnt_of "$1") * 8 )) ]] && grep -q '\[gpu-run-done\]' "$(part_log "$1")" 2>/dev/null; }
log_field() { grep -o "$2=[0-9.]*" "$1" 2>/dev/null | head -1 | cut -d= -f2; }

if [[ "$SUM_ONLY" == "1" ]]; then
  [[ -d "$LOGDIR/bins" ]] && pass "sum_only_logdir[$LOGDIR]" || { fail "sum_only" "LOGDIR=$LOGDIR has no bins/ (collect the part results there first)"; summary_exit; }
  RUN_START="$(now)"; RUN_END="$RUN_START"; WALL_S=0; GPUS=0
else
  [[ "$OWN_N" -ge 1 ]] && pass "own_chunks_${OWN_N}_of_${CHUNKS}" || { fail "own_chunks" "worker $WORKER_ID of $WORKER_TOTAL owns no chunk with CHUNKS=$CHUNKS"; summary_exit; }
  [[ -x "$CU_BIN" ]] && pass "cu_binary_present[$CU_BIN]" || { fail "cu_binary" "$CU_BIN missing (471_validate.sh builds it)"; summary_exit; }
  NGPU="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU')"
  [[ "$GPUS" == "auto" ]] && GPUS="$NGPU"
  [[ "$GPUS" -ge 1 && "$GPUS" -le "$NGPU" ]] && pass "gpus_${GPUS}_of_${NGPU}" || { fail "gpus" "GPUS=$GPUS but nvidia-smi lists $NGPU"; summary_exit; }
  apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr -d ' ')"
  [[ -z "$apps" ]] && pass "gpu_empty_before" || { fail "gpu_empty_before" "compute process(es) present: $apps"; summary_exit; }
  CUTB=28; [[ "$CHUNKS" == "1" ]] && CUTB=0     # one chunk: the input itself is run
  NEED_MB=$(( (RECORDS / CHUNKS + 1) * (CUTB + 24) * GPUS / 1000000 + 200 + RECORDS * 16 / 1000000 ))
  FREE_MB="$(df -BM . | awk 'NR==2{gsub("M","",$4); print $4}')"
  [[ "${FREE_MB:-0}" -ge "$NEED_MB" ]] && pass "disk_free_${FREE_MB}M (needs about ${NEED_MB} MB: one chunk and its snapshot a GPU, and the results)" || { fail "disk" "only ${FREE_MB} MB free, about ${NEED_MB} MB needed"; summary_exit; }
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

  EVENTS="$LOGDIR/2_chunk_events${WTAG}.tsv"; [[ -f "$EVENTS" ]] || printf 'chunk\tgpu\tstart\tend\trc\tkernel_ms\ttotal_sum\trecords\tkernel_ms_all_starts\n' > "$EVENTS"
  progress() {   # records done / own records, the kernel time so far, and what is left at that rate
    local k d=0 a=0 ms=0 v
    for ((k=0;k<CHUNKS;k++)); do own "$k" || continue; a=$(( a + $(cnt_of "$k") )); if chunk_done "$k"; then d=$(( d + $(cnt_of "$k") )); v="$(log_field "$(part_log "$k")" kernel_ms)"; ms="$(awk -v a="$ms" -v b="${v:-0}" 'BEGIN{printf "%.0f", a+b}')"; fi; done
    awk -v d="$d" -v a="$a" -v ms="$ms" -v g="$GPUS" 'BEGIN{ if (d==0) exit; left=ms*(a-d)/d; printf "[progress] records %d / %d (%.1f%%)  kernel time so far %.1f h  left about %.1f GPU-h = %.1f h on %d GPU(s), by records\n", d, a, 100*d/a, ms/3.6e6, left/3.6e6, left/3.6e6/g, g }'
  }
  worker() {
    local g="$1" k
    trap ':' INT TERM      # Ctrl+C: the kernels take their last snapshot themselves; this loop must live to write the chunk's line
    for ((k=0;k<CHUNKS;k++)); do
      own "$k" || continue
      [[ -f "$LOGDIR/STOP" ]] && { echo "[stop] gpu=$g: $LOGDIR/STOP is there, no new chunk"; return; }
      mkdir "$LOGDIR/lock/$k" 2>/dev/null || continue
      if chunk_done "$k"; then continue; fi
      local in off cnt start rc kms tot snap lg tries pid t0 lastsnap line pm kall; in="$(part_in "$k")"; off="$(off_of "$k")"; cnt="$(cnt_of "$k")"
      if [[ "$CHUNKS" == "1" ]]; then in="$INPUT"
      else
        tail -c "+$(( off * 28 + 1 ))" "$INPUT" | head -c "$(( cnt * 28 ))" > "$in"
        [[ "$(stat -c %s "$in")" -eq $(( cnt * 28 )) ]] || { echo "[chunk-error] chunk=$k: the cut has $(stat -c %s "$in") bytes for $(( cnt * 28 ))"; rm -f "$in"; continue; }
      fi
      snap="$(part_snap "$k")"; lg="$(part_log "$k")"
      if [[ -f "$lg" ]]; then tries="$(ls "${lg%.log}".try*.log 2>/dev/null | wc -l)"; mv "$lg" "${lg%.log}.try$((tries+1)).log"; fi      # an earlier start's log is kept
      declare -a SNAPENV=()
      if [[ "$SNAP_SEC" != "0" ]]; then
        SNAPENV+=("NQ_SNAP_OUT=$snap" "NQ_SNAP_SEC=$SNAP_SEC"); [[ -n "$SNAP_TEST_MB" ]] && SNAPENV+=("NQ_SNAP_TEST_MB=$SNAP_TEST_MB")
        if [[ -f "$snap" && -f "$snap.info" && "$(stat -c %s "$snap")" -eq $(( cnt * 8 )) ]]; then SNAPENV+=("NQ_SNAP_IN=$snap")
        elif [[ -f "$snap" ]]; then echo "[chunk-note] chunk=$k: $snap is not a whole snapshot of this chunk (size or note): the chunk starts from its first record"; fi
      fi
      start="$(now)"; echo "[chunk-start] $start chunk=$k gpu=$g records=$cnt (from record $off)$(printf '%s\n' "${SNAPENV[@]}" | grep -q '^NQ_SNAP_IN=' && echo " FROM THE SNAPSHOT $snap")"
      rm -f "$(part_res "$k")"
      env "${SNAPENV[@]}" NQ_REC_OUT="$(part_res "$k")" CUDA_VISIBLE_DEVICES="$g" NQ_MAX_BLOCKS="$MB" NQ_BLOCK="$BLOCK" NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB="$HMB" \
        "$CU_BIN" "$N" "$in" "$in.fold.$k" > "$lg" 2>&1 &
      pid=$!; t0=$(date +%s); lastsnap=""
      while kill -0 "$pid" 2>/dev/null; do
        sleep "$POLL_SEC"
        line="$(grep '^\[gpu-snap\] n=' "$lg" 2>/dev/null | tail -1)"
        if [[ -n "$line" && "$line" != "$lastsnap" ]]; then lastsnap="$line"
          echo "[snap] $(now) chunk=$k gpu=$g $(echo "$line" | awk -v c="$cnt" '{for(i=1;i<=NF;i++){split($i,q,"="); v[q[1]]=q[2]} printf "n=%s at %d:%02d:%02d: records done %s of %s (%.1f%%), copy %s s, write %s s", v["n"], int(v["at_s"]/3600), int(v["at_s"]/60)%60, int(v["at_s"])%60, v["nonzero"], v["of"], 100*v["nonzero"]/v["of"], v["copy_s"], v["write_s"]}')"; fi
        if [[ -f "$LOGDIR/STOP" ]] || { [[ "$CHUNK_LIMIT_H" != "0" ]] && (( $(date +%s) - t0 > CHUNK_LIMIT_H * 3600 )); }; then kill -TERM "$pid" 2>/dev/null; fi
      done
      wait "$pid"; rc=$?
      [[ "$CHUNKS" == "1" ]] || rm -f "$in"; rm -f "$in.fold.$k"
      kms="$(log_field "$lg" kernel_ms)"; tot="$(log_field "$lg" total_sum)"; pm="$(prior_ms "$k")"
      kall="?"; [[ -n "$kms" ]] && kall="$(awk -v a="$kms" -v b="$pm" 'BEGIN{printf "%.3f", a + b}')"
      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$k" "$g" "$start" "$(now)" "$rc" "${kms:-?}" "${tot:-?}" "$cnt" "$kall" >> "$EVENTS"
      if [[ "$rc" == "5" ]]; then echo "[chunk-stopped] $(now) chunk=$k gpu=$g rc=5: $(grep -o '\[gpu-snap-stop\].*' "$lg" | tail -1 | cut -c1-110)"
      elif [[ "$rc" != "0" ]]; then echo "[chunk-FAILED] $(now) chunk=$k gpu=$g rc=$rc: $(tail -1 "$lg" | cut -c1-110) -- its snapshot, if there is one, is kept: RESUME=1 goes on from it"
      else echo "[chunk-done] $(now) chunk=$k gpu=$g rc=$rc kernel_ms=${kms:-?} ($(hms "${kms:-0}")) with its earlier starts ${kall} total_sum=${tot:-?}"; [[ "$SNAP_SEC" != "0" ]] && rm -f "$snap" "$snap.tmp" "$snap.info" "$snap.info.tmp"; fi      # done: the results file has it all
      progress
    done
  }
  RUN_START="$(now)"; T_RUN0=$(date +%s)
  trap 'echo "[stop] signal: STOP is set, every running kernel takes one more snapshot and ends"; touch "$LOGDIR/STOP"' INT TERM
  info "run_start" "$RUN_START  N=$N chunks=$CHUNKS own=$OWN_N gpus=$GPUS ${BLOCK}x${MB} binary=$CU_BIN snapshot every ${SNAP_SEC}s limit/chunk=${CHUNK_LIMIT_H}h"
  declare -a WPIDS=()
  for ((g=0;g<GPUS;g++)); do worker "$g" & WPIDS+=($!); sleep 2; done
  for p in "${WPIDS[@]}"; do while kill -0 "$p" 2>/dev/null; do wait "$p"; done; done
  cleanup; trap - EXIT INT TERM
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
  else info "resume_hint" "stopped or incomplete: run again with RESUME=1 (or LOGDIR=$LOGDIR); a chunk with a snapshot goes on from it"; [[ "$ALL_PRESENT" == "1" ]] || { progress; summary_exit; }; fi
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
read -r KSUM KMIN KMAX KN < <(cat "$LOGDIR"/2_chunk_events*.tsv 2>/dev/null | awk -F'\t' '$1!="chunk" && $5=="0" && $6+0>0 {v[$1]=($9+0>0 ? $9 : $6)} END{for(k in v){s+=v[k]; n++; if(min==""||v[k]<min)min=v[k]; if(v[k]>max)max=v[k]} printf "%.1f %.1f %.1f %d\n", s, min, max, n}')
for f in "$LOGDIR"/clk*_gpu*.tsv; do [[ -f "$f" ]] || continue
  read -r SMM SMN TM PW < <(awk -F, 'NR>1 && $2+0>0 && $6+0>50 && $4+0>150 {s+=$2; n++; p+=$4; if(min==""||$2<min)min=$2; if($5>t)t=$5} END{if(n) printf "%.1f %d %d %.0f\n", s/n, min, t, p/n; else print "? ? ? ?"}' "$f")
  info "$(basename "$f" .tsv)" "sm_mean=$SMM sm_min=$SMN temp_max=${TM}C power_mean=${PW}W (loaded samples)"
done
info "TIMING" "sum_kernel_ms=$KSUM ($(hms "$KSUM")) chunks=$KN shortest=$KMIN longest=$KMAX wall_s=$WALL_S (a chunk's time is the sum over its starts; a start that ended without a stop line counts up to its last snapshot)"
[[ "$KN" == "$CHUNKS" ]] || info "TIMING_note" "kernel_ms known for $KN of $CHUNKS chunks (the events files of the other machines not collected?)"
printf 'N\tchunks\tgpus\trecords\tsum_kernel_ms\tmin_chunk_ms\tmax_chunk_ms\twall_s\ttotal_sum\toracle\tresults_sha\tstart\tend\n%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
  "$N" "$CHUNKS" "$GPUS" "$RECORDS" "$KSUM" "$KMIN" "$KMAX" "$WALL_S" "${TOT_LOG:-?}" "$ORACLE" "$SHA / per-record $SHA_REC" "$RUN_START" "$RUN_END" > "$LOGDIR/${REV}_run_results.tsv"
[[ "$SUM_ONLY" == "1" ]] || { echo "=== $REV run env (post) $(now) ==="; nvidia-smi 2>&1; } > "$LOGDIR/99_env_post${WTAG}.txt" 2>&1
TARBALL="${LOGDIR}_logs.tar.gz"; tar czf "$TARBALL" --exclude='bins' --exclude='tmp' --exclude='lock' "$LOGDIR" 2>/dev/null && pass "tarball_created[$TARBALL] (logs only; the results stay in $LOGDIR/bins)" || info "tarball_created" "tar failed"
summary_exit
