#!/usr/bin/env bash
# 469_g5_26_run.sh -- N = 5 .. 26 on this machine in one go, every GPU: the record of the g5.12xlarge (A10G x 4).
#
#   N =  5 .. 22   ./469Py_kernel_maxd16_final -g 5 22      one GPU (GPU 0); seconds to minutes a board size: cutting them up would
#                                                           only add its own cost. The .py prints its usual table rows.
#   N = 23 .. 25   bash 469_run26.sh, ./469_kernel_maxd16   in chunks on every GPU (16 / 32 / 48 chunks); the oracle, and for N = 23 and 25
#                                                           the single run's results.bin (HARD)
#   N = 26         bash 469_run26.sh, ./469_kernel_n26      in 64 chunks on every GPU; the oracle (HARD)
#
# One table row a board size, in the .py's format. For N >= 23 the time of the row is the WALL CLOCK on the GPUs of this machine;
# the closing table adds the single-GPU equivalent (the sum of the chunks' kernel times), which is what compares with NQ_CRunner.
# It stops at the first board size that fails.
#
# Everything is kept in RUNDIR (default 469_g5_26_logs). Started again with the same RUNDIR it goes on where it stopped: finished board
# sizes are not run again, and a board size in chunks resumes at its chunk borders (469_run26.sh).
#   STOP between chunks: touch <RUNDIR>/N<nn>/STOP   (the GPUs finish their chunks; then this script stops too)
#
# USAGE (inside screen)
#   set -o pipefail; bash 469_g5_26_run.sh 2>&1 | tee -a 469_g5_26_stdout.log
#   about 100 hours on 4 x A10G: -g 5 22 4 min, N=23 7 min, N=24 1 h, N=25 9 h, N=26 89 h.
set -u
REV=469
PY_BIN="${PY_BIN:-./469Py_kernel_maxd16_final}"; CU_BIN="${CU_BIN:-./469_kernel_maxd16}"; N26_BIN="${N26_BIN:-./469_kernel_n26}"; RUNNER="${RUNNER:-469_run26.sh}"
CUOBJDUMP="${CUOBJDUMP:-/usr/local/cuda/bin/cuobjdump}"; SASS_CHECK="${SASS_CHECK:-1}"
RUNDIR="${RUNDIR:-469_g5_26_logs}"; LO="${LO:-5}"; HI="${HI:-26}"; G_HI="${G_HI:-22}"
SHA_D=de5a076e63289e1c; SHA_N=e114f6f974d1d1f6
declare -A IN=([19]="constellations_N19_6.bin.soa_ref_361.bin.maxd14only_363.bin.sched394f.bin" [20]="constellations_N20_6.bin.soa_ref_361.bin.maxd14only_363.bin.sched394f.bin" [21]="constellations_N21_6.bin.soa_ref_361.bin.maxd14only_363.bin.sched394f.bin" [22]="constellations_N22_7.bin.soa_ref_361.bin.maxd14only_363.bin.sched394f.bin" [23]="constellations_N23_7.bin.soa_ref_361.bin.maxd16only_413.bin.sched394f.bin" [24]="constellations_N24_7.bin.soa_ref_361.bin.d16only_415.bin.sched394f.bin" [25]="constellations_N25_7.bin.soa_ref_361.bin.d17only_417.bin.sched394f.bin" [26]="constellations_N26_7.bin.soa_ref_361.bin.d18only_469.bin.sched394f.bin")
declare -A ORACLE=([23]="${ORACLE23:-24233937684440}" [24]="${ORACLE24:-227514171973736}" [25]="${ORACLE25:-2207893435808352}" [26]="${ORACLE26:-22317699616364044}")
declare -A CHUNKS=([23]="${CHUNKS23:-16}" [24]="${CHUNKS24:-32}" [25]="${CHUNKS25:-48}" [26]="${CHUNKS26:-64}")
declare -A REFSHA=([23]="${REF23-b56eeda5}" [24]="${REF24-}" [25]="${REF25-f4b799a3}" [26]="")      # production's results.bin on NQ_CRunner (64 x 1120)
declare -A BIN=([23]="$CU_BIN" [24]="$CU_BIN" [25]="$CU_BIN" [26]="$N26_BIN")
PASS=0; FAIL=0; FAILED=()
pass() { PASS=$((PASS+1)); echo "OK    $1"; }
fail() { FAIL=$((FAIL+1)); FAILED+=("$1"); echo "FAIL  $1: $2"; }
info() { echo "INFO  $1: $2"; }
banner() { echo; echo "======================================================"; echo "$*"; echo "======================================================"; }
locate() { for d in . ../15Bit_codon_GPU_C-Runner; do [[ -s "$d/$1" ]] && { echo "$d/$1"; return; }; done; }
dtext() { awk -v ms="${1:-0}" 'BEGIN{ s=ms/1000; d=int(s/86400); s-=d*86400; h=int(s/3600); m=int((s-h*3600)/60); x=s-h*3600-m*60; t=sprintf("%d:%02d:%06.3f", h, m, x); if (d==1) t="1 day, " t; else if (d>1) t=d " days, " t; print t }'; }
row() { printf '%2d:%18s%17d%21s    %s\n' "$1" "$2" 0 "$3" "$4"; }
finish() {
  [[ -n "${CLK_PID:-}" ]] && kill "$CLK_PID" 2>/dev/null
  banner "N = $LO .. $HI on $(hostname) ($NGPU x $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)), $(date -Is)"
  echo " N:             Total           Unique         hh:mm:ss.ms"
  [[ -s "$RUNDIR/table.txt" ]] && cat "$RUNDIR/table.txt"
  if [[ -s "$RUNDIR/chunked.tsv" ]]; then
    echo; echo "N >= 23: the row is the wall clock on the GPUs here. The single-GPU equivalent (the sum of the chunks' kernel times):"
    awk -F'\t' '{printf "  N=%s  chunks %s  GPUs %s  wall %s  single-GPU equivalent %s (kernel_ms %s)  results.bin %s\n", $1, $2, $3, $4, $5, $6, $7}' "$RUNDIR/chunked.tsv"
  fi
  TB="${RUNDIR%_logs}_logs.tar.gz"; tar czf "$TB" --exclude='bins' --exclude='tmp' --exclude='lock' "$RUNDIR" 2>/dev/null && echo "tarball: $TB (logs only; the results stay in $RUNDIR/N*/bins)"
  echo; echo "===== ${REV}_g5_26 summary ====="; echo "OK=$PASS  FAIL=$FAIL"; for c in "${FAILED[@]}"; do echo "  - $c"; done
  [[ "$FAIL" -gt 0 ]] && exit 1; exit 0
}
sass_sha() { "$CUOBJDUMP" -sass "$1" 2>/dev/null | python3 -c '
import sys,re,hashlib
out={};cur=None
for line in sys.stdin:
    m=re.match(r"\s*Function\s*:\s*(\S+)",line)
    if m: cur=m.group(1); out[cur]=[]; continue
    if cur is None: continue
    m=re.match(r"\s*/\*([0-9a-fA-F]+)\*/\s*(.*?);\s*(/\*.*\*/)?\s*$",line)
    if m: out[cur].append(m.group(2).strip())
k=[k for k in out if "kernel_qmrv_gpu" in k]
print(hashlib.sha256("\n".join(out[k[0]]).encode()).hexdigest()[:16] if len(k)==1 else "CANNOT_LOCATE")'; }

banner "469: N = $LO .. $HI in one go"
NGPU="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU')"
mkdir -p "$RUNDIR"; touch "$RUNDIR/table.txt"
for f in "$PY_BIN" "$CU_BIN" "$N26_BIN" "$RUNNER"; do [[ -s "$f" ]] && pass "file_present[$f]" || { fail "file_present[$f]" "missing (469_validate.sh builds the binaries)"; finish; }; done
grep -q '2_wall' "$RUNNER" && pass "runner_is_r3 (keeps its wall clock over a resume)" || { fail "runner" "$RUNNER is not the r3 one"; finish; }
if [[ "$SASS_CHECK" == "1" ]]; then
  sd="$(sass_sha "$CU_BIN")"; sn="$(sass_sha "$N26_BIN")"
  [[ "$sd" == "$SHA_D" && "$sn" == "$SHA_N" ]] && pass "kernels_are_469s (default $sd = 468's, N26 $sn)" || { fail "kernels" "default $sd (expected $SHA_D), N26 $sn (expected $SHA_N)"; finish; }
fi
for n in 19 20 21 22; do   # the .py looks for its inputs here: link the ones the other directory has (it builds what is missing)
  [[ -e "${IN[$n]}" ]] || { src="$(ls ../15Bit_codon_GPU_C-Runner/${IN[$n]%%.bin*}.bin 2>/dev/null)"; [[ -n "$src" ]] && ln -sf ../15Bit_codon_GPU_C-Runner/"$(basename "${IN[$n]%%.bin*}")".bin* . 2>/dev/null; }
done
declare -A INP
for n in 23 24 25 26; do
  [[ "$n" -ge "$LO" && "$n" -le "$HI" ]] || continue
  INP[$n]="$(locate "${IN[$n]}")"; [[ -n "${INP[$n]}" ]] && pass "input_located[N=$n] ${INP[$n]} ($(( $(stat -Lc %s "${INP[$n]}") / 28 )) records)" || { fail "input_located[N=$n]" "${IN[$n]} not found"; finish; }
done
apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr -d ' ' | tr '\n' ' ')"
[[ -z "${apps// /}" ]] && pass "gpu_empty_before ($NGPU GPU(s))" || { fail "gpu_empty_before" "compute process(es) present: $apps"; finish; }
{ echo "=== $REV g5_26 env $(date -Is) ==="; uname -a; nvidia-smi 2>&1; df -h . 2>&1; free -g 2>&1; sha256sum "$CU_BIN" "$N26_BIN" "$PY_BIN"; } >> "$RUNDIR/00_env.txt" 2>&1

# ---- N = LO .. G_HI: the .py's own path, one GPU
if [[ "$LO" -le "$G_HI" ]]; then
  GH=$(( HI < G_HI ? HI : G_HI ))
  banner "N = $LO .. $GH: $PY_BIN -g $LO $GH   (GPU 0)"
  if [[ -s "$RUNDIR/g_stdout.log" && "$(grep -cE '^ *[0-9]+: .* ok$' "$RUNDIR/g_stdout.log")" -ge $(( GH - (LO > 6 ? LO : 6) + 1 )) ]]; then info "g" "done before in $RUNDIR: not run again"; grep -E '^ *[0-9]+:' "$RUNDIR/g_stdout.log"
  else
    echo "time,sm_mhz,mem_mhz,power_w,temp_c,util_pct" > "$RUNDIR/g_clk.tsv"
    ( while true; do nvidia-smi -i 0 --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader,nounits 2>/dev/null; sleep 2; done ) >> "$RUNDIR/g_clk.tsv" 2>/dev/null & CLK_PID=$!
    CL="${REV}_crunner_logs"; [[ -d "$CL" ]] && mv "$CL" "${CL}.before_$(date +%Y%m%d_%H%M%S)"
    env -u NQ_REC_OUT -u NQ_MAX_BLOCKS -u NQ_BLOCK -u NQ_LOGIC CUDA_VISIBLE_DEVICES=0 "$PY_BIN" -g "$LO" "$GH" 2>&1 | tee "$RUNDIR/g_stdout.log" | grep --line-buffered -E '^ *[0-9]+:|^ *N:|GPU mode'; G_RC=${PIPESTATUS[0]}
    kill "$CLK_PID" 2>/dev/null; wait "$CLK_PID" 2>/dev/null || true; CLK_PID=""
    cp -rp "$CL" "$RUNDIR/" 2>/dev/null || true
  fi
  grep -E '^ *[0-9]+:' "$RUNDIR/g_stdout.log" > "$RUNDIR/table.txt"
  NOK="$(grep -cE '^ *[0-9]+: .* ok$' "$RUNDIR/g_stdout.log")"; WANT=$(( GH - (LO > 6 ? LO : 6) + 1 ))
  [[ "${G_RC:-0}" == "0" && "$NOK" -eq "$WANT" ]] && pass "g_${LO}_${GH}: $NOK rows ok (N = 5 has no known total in the .py's table)" || { fail "g_${LO}_${GH}" "rc=${G_RC:-0}, $NOK rows ok of $WANT ($RUNDIR/g_stdout.log)"; finish; }
  for n in 19 20 21 22; do lg="$RUNDIR/${REV}_crunner_logs/crunner_$(basename "$CU_BIN")_N${n}.log"; [[ -s "$lg" ]] && info "N=$n" "kernel_ms=$(grep -o 'kernel_ms=[0-9.]*' "$lg" | head -1 | cut -d= -f2)"; done
fi

# ---- N = 23 .. HI: in chunks on every GPU
for n in 23 24 25 26; do
  [[ "$n" -ge "$LO" && "$n" -le "$HI" ]] || continue
  D="$RUNDIR/N$n"
  banner "N = $n: bash $RUNNER   (${CHUNKS[$n]} chunks, $NGPU GPU(s), ${BIN[$n]})"
  if [[ -s "$D/${REV}_run_results.tsv" ]] && grep -q "	${ORACLE[$n]}	${ORACLE[$n]}	" "$D/${REV}_run_results.tsv"; then info "N=$n" "done before in $D: not run again"
  else
    N="$n" INPUT="${INP[$n]}" CHUNKS="${CHUNKS[$n]}" ORACLE="${ORACLE[$n]}" REF_SHA="${REFSHA[$n]}" CU_BIN="${BIN[$n]}" LOGDIR="$D" bash "$RUNNER" 2>&1 | tee -a "$RUNDIR/N${n}_stdout.log" | grep --line-buffered -E '^\[chunk-(start|done)\]|^\[progress\]|^\[stop\]|^FAIL|oracle_MATCH|results_are|TIMING|clk_gpu|resume'; rc=${PIPESTATUS[0]}
    if [[ "$rc" != "0" || ! -s "$D/${REV}_run_results.tsv" ]]; then
      if [[ -f "$D/STOP" ]]; then info "N=$n" "stopped at a chunk border ($D/STOP). Start this script again to go on."; finish; fi
      row "$n" 0 "-" "ng(see $RUNDIR/N${n}_stdout.log)"; fail "N=$n" "rc=$rc ($(grep -E '^FAIL' "$RUNDIR/N${n}_stdout.log" | tail -2 | tr '\n' ' ' | cut -c1-200))"; finish
    fi
  fi
  IFS=$'\t' read -r _n _k _g _rec ksum _kmin _kmax wall tot orc sha _rest < <(tail -1 "$D/${REV}_run_results.tsv")
  st="ok"; [[ "$tot" == "${ORACLE[$n]}" ]] || st="ng($tot!=${ORACLE[$n]})"
  sed -i "/^$n:/d" "$RUNDIR/table.txt"; row "$n" "$tot" "$(dtext $(( wall * 1000 )))" "$st" >> "$RUNDIR/table.txt"
  grep "^$n:" "$RUNDIR/table.txt"
  touch "$RUNDIR/chunked.tsv"; sed -i "/^$n	/d" "$RUNDIR/chunked.tsv"; printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$n" "${CHUNKS[$n]}" "$_g" "$(dtext $(( wall * 1000 )))" "$(dtext "$ksum")" "$ksum" "$sha" >> "$RUNDIR/chunked.tsv"
  [[ "$st" == "ok" ]] && pass "N=$n total=$tot == the known total; wall $(dtext $(( wall * 1000 ))) on $_g GPU(s); single-GPU equivalent $(dtext "$ksum")" || { fail "N=$n" "total $tot, known ${ORACLE[$n]}"; finish; }
done
finish
