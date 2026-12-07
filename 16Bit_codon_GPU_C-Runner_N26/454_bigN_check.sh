#!/usr/bin/env bash
# 454_bigN_check.sh -- after 454_validate.sh (r2, OK=38): does the rule of QMRV_FSC 3 give the same at larger N?
#   CPU (no GPU): on an evenly spaced slice of each N of NS, the per-record results of f3 == the default's (HARD: the rows' pos are
#   larger at N=23 .. 25, and f3 has only run N=21 so far), and trips(f3) / trips(default)  (N=21: 0.8706).
#   GPU: at each N of GPUNS, 64 x 1120, the four binaries 454_validate.sh left: A (default), F1, F2, F3. HARD: oracle, MATCH,
#   results.bin sha == production's. Then the same readings as 454: the parts, and B = F3 - (F2 - F1) - 0.013.
#   Nothing is adopted here.
# Run:  bash 454_bigN_check.sh 2>&1 | tee 454_bigN_check_stdout.log     (defaults NS="22 23 24 25", GPUNS="22": about 25 minutes;
#       GPUNS="22 23" adds four runs of N=23, about 2.5 hours;  GPUNS="" is the CPU part only)
set -u
REV=454; CU_SRC="${REV}_kernel_maxd16.cu"; CU_BIN="${REV}_kernel_maxd16"
NS="${NS:-22 23 24 25}"; GPUNS="${GPUNS-22}"; CPU_TIMEOUT="${CPU_TIMEOUT:-40m}"
declare -A IN=([21]="constellations_N21_6.bin.soa_ref_361.bin.maxd14only_363.bin.sched394f.bin" [22]="constellations_N22_7.bin.soa_ref_361.bin.maxd14only_363.bin.sched394f.bin" [23]="constellations_N23_7.bin.soa_ref_361.bin.maxd16only_413.bin.sched394f.bin" [24]="constellations_N24_7.bin.soa_ref_361.bin.d16only_415.bin.sched394f.bin" [25]="constellations_N25_7.bin.soa_ref_361.bin.d17only_417.bin.sched394f.bin")
declare -A ORACLE=([21]=314666222712 [22]=2691008701644 [23]=24233937684440 [24]=227514171973736 [25]=2207893435808352)
declare -A BINSHA=([21]=aaee8e89 [22]=756cffdf [23]=b56eeda5 [24]=ca1aecec [25]=f4b799a3)
declare -A PROD=([21]=29916.008 [22]=255024.078 [23]=2232406.750 [24]=20325846 [25]=194223504)
declare -A EVERY=([21]=4000 [22]=60000 [23]=150000 [24]=400000 [25]=1500000)
[[ -n "${SHA_OVERRIDE:-}" ]] && for n in 21 22 23 24 25; do BINSHA[$n]="$SHA_OVERRIDE"; done
PASS=0; FAIL=0
TS="$(date +%Y%m%d_%H%M%S)"; LOGDIR="${LOGDIR:-${REV}_bigN_${TS}}"; mkdir -p "$LOGDIR/bins"
pass() { PASS=$((PASS+1)); echo "OK    $1"; }
fail() { FAIL=$((FAIL+1)); echo "FAIL  $1: $2"; }
info() { echo "INFO  $1: $2"; }
ratio() { awk -v a="$1" -v b="$2" 'BEGIN{ if (b+0 == 0) print "nan"; else printf "%.4f", a/b }'; }
field() { grep -o "$2=[0-9.]*" "$1" 2>/dev/null | head -1 | cut -d= -f2; }
locate() { for d in . ../15Bit_codon_GPU_C-Runner; do [[ -s "$d/$1" ]] && { echo "$d/$1"; return; }; done; }
finish() { rm -rf "$LOGDIR/bins"; tar czf "${LOGDIR}.tar.gz" "$LOGDIR" 2>/dev/null && echo "tarball: ${LOGDIR}.tar.gz"; echo; echo "===== ${REV} bigN summary ====="; echo "OK=$PASS  FAIL=$FAIL"; [[ "$FAIL" -gt 0 ]] && exit 1; exit 0; }

echo; echo "=== CPU: f3 against the default on a slice of each N ($NS) ==="
[[ -s "$CU_SRC" ]] || { fail "file_present[$CU_SRC]" "missing"; finish; }
gcc -O2 -x c -DQMRV_STATS -o "$LOGDIR/bins/cpu_sd" "$CU_SRC" -lm > "$LOGDIR/gcc.log" 2>&1; gcc -O2 -x c -DQMRV_STATS -DQMRV_FSC=3 -o "$LOGDIR/bins/cpu_s3" "$CU_SRC" -lm >> "$LOGDIR/gcc.log" 2>&1
[[ -x "$LOGDIR/bins/cpu_sd" && -x "$LOGDIR/bins/cpu_s3" ]] || { fail "gcc_build" "$(grep -m2 error "$LOGDIR/gcc.log")"; finish; }
declare -A INP
for n in $NS; do
  INP[$n]="$(locate "${IN[$n]}")"; [[ -n "${INP[$n]}" ]] || { info "CPU[N=$n]" "input ${IN[$n]} not found: left out"; continue; }
  python3 - "${INP[$n]}" "$LOGDIR/bins/slice_N$n.bin" "${EVERY[$n]}" <<'PYEOF'
import sys, os
src, dst, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
n = os.path.getsize(src) // 28
with open(src, 'rb') as f, open(dst, 'wb') as g:
    for i in range(k // 2, n, k):
        f.seek(28 * i); g.write(f.read(28))
PYEOF
  ( NQ_LOGIC=qmrv timeout "$CPU_TIMEOUT" "$LOGDIR/bins/cpu_sd" "$n" "$LOGDIR/bins/slice_N$n.bin" "$LOGDIR/bins/s${n}_d.bin" > "$LOGDIR/cpu_N${n}_d.log" 2>&1 ) &
  ( NQ_LOGIC=qmrv timeout "$CPU_TIMEOUT" "$LOGDIR/bins/cpu_s3" "$n" "$LOGDIR/bins/slice_N$n.bin" "$LOGDIR/bins/s${n}_3.bin" > "$LOGDIR/cpu_N${n}_f3.log" 2>&1 ) &
done
wait
for n in $NS; do
  [[ -n "${INP[$n]:-}" ]] || continue
  recs=$(( $(stat -c %s "$LOGDIR/bins/slice_N$n.bin" 2>/dev/null || echo 0) / 28 ))
  td="$(field "$LOGDIR/cpu_N${n}_d.log" trips)"; t3="$(field "$LOGDIR/cpu_N${n}_f3.log" trips)"
  sd="$(field "$LOGDIR/cpu_N${n}_d.log" scans)"; s3="$(field "$LOGDIR/cpu_N${n}_f3.log" scans)"
  if [[ -z "$td" || -z "$t3" ]]; then
    if grep -q 'QMRV-FSC\|QMRV-STATE\|OVERFLOW' "$LOGDIR/cpu_N${n}_f3.log"; then fail "CPU[N=$n]_f3_stopped" "$(grep -m1 'QMRV-\|OVERFLOW' "$LOGDIR/cpu_N${n}_f3.log" | cut -c1-160)"
    else info "CPU[N=$n]" "not finished within $CPU_TIMEOUT ($recs records): no reading"; fi
  elif cmp -s "$LOGDIR/bins/s${n}_d.bin" "$LOGDIR/bins/s${n}_3.bin"; then pass "CPU[N=$n] f3 == default per record ($recs records, every ${EVERY[$n]}-th, total_sum=$(field "$LOGDIR/cpu_N${n}_f3.log" total_sum)); trips $(ratio "$t3" "$td"), scans $(ratio "${s3:-0}" "${sd:-0}")"
  else fail "CPU[N=$n]_f3_vs_default" "the per-record outputs differ ($LOGDIR/cpu_N${n}_*.log)"; fi
done
[[ "$FAIL" -gt 0 ]] && { echo "a CPU check failed: the GPU cells are not run"; finish; }
[[ -z "$GPUNS" ]] && { info "GPU" "left out (GPUNS is empty)"; finish; }

echo; echo "=== GPU: A, F1, F2, F3 at N = $GPUNS, 64 x 1120 ==="
for b in "$CU_BIN" "${CU_BIN}_f1" "${CU_BIN}_f2" "${CU_BIN}_f3"; do [[ -x "$b" ]] || { fail "binary_present[$b]" "run 454_validate.sh first (it builds the four)"; finish; }; done
declare -A KMS
run_cell() { # TAG BINARY N
  local tag="$1" bin="$2" n="$3" lg="$LOGDIR/cell_$1.log" out="$LOGDIR/bins/$1_results.bin"
  local apps; apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr -d ' ')"; [[ -z "$apps" ]] || { fail "${tag}_gpu_empty_before" "compute process(es) present: $apps"; return 1; }
  echo "time,sm_mhz,mem_mhz,power_w,temp_c,util_pct" > "$LOGDIR/clk_${tag}.tsv"
  ( while true; do nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader,nounits 2>/dev/null; sleep 2; done ) >> "$LOGDIR/clk_${tag}.tsv" 2>/dev/null &
  local clkpid=$!
  env -u NQ_PAD_MB -u NQ_CARVEOUT -u NQ_EXTRA_CTX -u NQ_LAYOUT -u NQ_REC_OUT NQ_BLOCK=64 NQ_MAX_BLOCKS=1120 NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 \
    timeout --signal=TERM --kill-after=60s 90m "./$bin" "$n" "${INP[$n]}" "$out" "${ORACLE[$n]}" > "$lg" 2>&1; local rc=$?
  kill "$clkpid" 2>/dev/null; wait "$clkpid" 2>/dev/null || true
  local kms tot sha="-" pw; kms="$(field "$lg" kernel_ms)"; tot="$(field "$lg" total_sum)"
  [[ -s "$out" ]] && sha="$(sha256sum "$out" | cut -c1-8)"; rm -f "$out"
  pw="$(awk -F, 'NR>1 && $6+0>50 {w+=$4; c+=$2; k++} END{ if (k) printf "%.0f W, SM %.0f MHz", w/k, c/k; else printf "-" }' "$LOGDIR/clk_${tag}.tsv")"
  if [[ "$rc" == "0" && -n "$kms" && "$tot" == "${ORACLE[$n]}" ]] && grep -q '\[gpu-run-correctness\] MATCH' "$lg" && grep -q '\[gpu-config\] BLOCK=64 MAX_BLOCKS=1120 ' "$lg"; then
    KMS[$tag]="$kms"; pass "$tag [$bin, N=$n, 64x1120] kernel_ms=$kms total_sum=$tot MATCH | $pw$([[ -n "${KMS[A$n]:-}" && "$tag" != "A$n" ]] && echo " | $(ratio "$kms" "${KMS[A$n]}") x A$n")"
  else fail "$tag" "rc=$rc total_sum=${tot:-?} (oracle ${ORACLE[$n]}), kernel_ms=${kms:-?} ($(tail -1 "$lg" | cut -c1-140))"; return 1; fi
  [[ "$sha" == "${BINSHA[$n]}" ]] && pass "${tag}_results_sha_is_productions ($sha)" || { fail "${tag}_results_sha" "$sha, production's is ${BINSHA[$n]}"; return 1; }
}
for n in $GPUNS; do
  [[ -n "${INP[$n]:-}" ]] || INP[$n]="$(locate "${IN[$n]}")"; [[ -n "${INP[$n]}" ]] || { fail "input_located[N=$n]" "${IN[$n]} not found"; continue; }
  run_cell "A$n" "$CU_BIN" "$n" || finish
  run_cell "F1_$n" "${CU_BIN}_f1" "$n" || finish
  run_cell "F2_$n" "${CU_BIN}_f2" "$n" || finish
  run_cell "F3_$n" "${CU_BIN}_f3" "$n" || finish
  R1="$(ratio "${KMS[F1_$n]}" "${KMS[A$n]}")"; R2="$(ratio "${KMS[F2_$n]}" "${KMS[A$n]}")"; R3="$(ratio "${KMS[F3_$n]}" "${KMS[A$n]}")"
  info "N=$n" "A = ${KMS[A$n]} ms = $(ratio "${KMS[A$n]}" "${PROD[$n]}") x production's ${PROD[$n]}; F1 $R1, F2 $R2, F3 $R3 (N=21: 1.0487, 1.0859, 1.0190)"
  info "N=$n parts" "twice = $(awk -v a="$R1" 'BEGIN{printf "%+.4f", a-1}'), the mask of pos = $(awk -v a="$R1" -v b="$R2" 'BEGIN{printf "%+.4f", b-a}'), the rule = $(awk -v b="$R2" -v c="$R3" 'BEGIN{printf "%+.4f", c-b}')"
  info "N=$n B_estimate" "$(awk -v a="$R1" -v b="$R2" -v c="$R3" 'BEGIN{printf "%.4f", c-(b-a)-0.013}') (N=21: 0.9688; <= 0.97 -> the build that keeps the rows by pos is worth writing)"
done
finish
