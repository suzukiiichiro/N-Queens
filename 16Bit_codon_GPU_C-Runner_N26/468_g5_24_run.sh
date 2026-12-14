#!/usr/bin/env bash
# 468_g5_24_run.sh -- a long run: ./468Py_kernel_maxd16_final -g LO HI with the clock recorded, the recorder stopped when the run ends,
#   the sha of every results.bin, a summary a line an N, and one tarball. Nothing is built: the binaries are those 468_validate.sh left.
# Run:  bash 468_g5_24_run.sh                  (-g 5 24: about 4 h 20 min; N=24 about 3 h 45 min.  LO=5 HI=24 are the defaults.)
#       LO=25 HI=25 bash 468_g5_24_run.sh      (N=25 alone: about 35 h 30 min)
# Out:  468_g<LO>_<HI>_stdout.log, _clk.csv, _sha.txt, _summary.txt, 468_crunner_logs/  ->  468_g<LO>_<HI>_logs.tar.gz
set -u
REV=468; PY_BIN="${REV}Py_kernel_maxd16_final"; CU_BIN="${REV}_kernel_maxd16"; LO="${LO:-5}"; HI="${HI:-24}"
CUOBJDUMP="${CUOBJDUMP:-/usr/local/cuda/bin/cuobjdump}"; SASS_WANT="${SASS_WANT:-de5a076e63289e1c}"; CLK_INTERVAL="${CLK_INTERVAL:-5}"
P="${REV}_g${LO}_${HI}"; CL="${REV}_crunner_logs"; TS="$(date +%Y%m%d_%H%M%S)"; SUM="${P}_summary.txt"
declare -A WAS=([19]=397.223 [20]=2873.197 [21]=22101.521 [22]=188532.359 [23]=1632518.000 [24]=14665951 [25]=194223504)      # 466's production values (N=25: 452's, the last one run)
for f in "$PY_BIN" "$CU_BIN"; do [[ -x "./$f" ]] || { echo "no ./$f here: run 468_validate.sh first (it builds both)"; exit 1; }; done
apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr -d ' ')"; [[ -z "$apps" ]] || { echo "the GPU is in use: $apps"; exit 1; }
# the kernel that -g will run must be 468's default build (QMRV_JMP 1)
s="$("$CUOBJDUMP" -sass "./$CU_BIN" 2>/dev/null | python3 -c '
import sys,re,hashlib
out={};cur=None
for line in sys.stdin:
    m=re.match(r"\s*Function\s*:\s*(\S+)",line)
    if m: cur=m.group(1); out[cur]=[]; continue
    if cur is None: continue
    m=re.match(r"\s*/\*([0-9a-fA-F]+)\*/\s*(.*?);\s*(/\*.*\*/)?\s*$",line)
    if m: out[cur].append(m.group(2).strip())
k=[k for k in out if "kernel_qmrv_gpu" in k]
print(hashlib.sha256("\n".join(out[k[0]]).encode()).hexdigest()[:16] if len(k)==1 else "CANNOT_LOCATE")' 2>/dev/null)"
[[ "$s" == "$SASS_WANT" ]] || { echo "STOP: ./$CU_BIN has SASS '${s:-?}', 468's default build is $SASS_WANT (rebuild with 468_validate.sh, or SASS_WANT=... to override)"; exit 1; }
[[ -d "$CL" ]] && mv "$CL" "${CL}.before_${TS}"
: > "$SUM"; say() { echo "$*" | tee -a "$SUM"; }
say "$P  start $(date -Is)  ./$CU_BIN SASS $s"
touch "${P}_start.mark"
echo "time,sm_mhz,mem_mhz,power_w,temp_c,util_pct" > "${P}_clk.csv"
( while true; do nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader,nounits 2>/dev/null; sleep "$CLK_INTERVAL"; done ) >> "${P}_clk.csv" 2>/dev/null &
CLK_PID=$!; trap 'kill "$CLK_PID" 2>/dev/null' EXIT
env -u NQ_REC_OUT -u NQ_MAX_BLOCKS -u NQ_BLOCK -u NQ_LOGIC "./$PY_BIN" -g "$LO" "$HI" 2>&1 | tee "${P}_stdout.log"; RC="${PIPESTATUS[0]}"
kill "$CLK_PID" 2>/dev/null; wait "$CLK_PID" 2>/dev/null; trap - EXIT
say "$P  end   $(date -Is)  rc=$RC"
: > "${P}_sha.txt"; BAD=0
for n in $(seq "$LO" "$HI"); do
  lg="$CL/crunner_${CU_BIN}_N${n}.log"; [[ -s "$lg" ]] || continue
  kms="$(grep -o 'kernel_ms=[0-9.]*' "$lg" | head -1 | cut -d= -f2)"; tot="$(grep -o 'total_sum=[0-9]*' "$lg" | head -1 | cut -d= -f2)"
  out="$(ls -t "/tmp/crunner_N${n}_results_reordered.bin" "/tmp/crunner_N${n}_results.bin" 2>/dev/null | head -1)"; sha="-"
  [[ -n "$out" && "$out" -nt "${P}_start.mark" ]] && { sha="$(sha256sum "$out" | cut -c1-16)"; echo "$sha  N=$n  $out" >> "${P}_sha.txt"; }
  ok="MATCH"; grep -q '\[gpu-run-correctness\] MATCH' "$lg" || { ok="NO MATCH"; BAD=$((BAD+1)); }
  r="-"; [[ -n "${WAS[$n]:-}" && -n "$kms" ]] && r="$(awk -v a="$kms" -v b="${WAS[$n]}" 'BEGIN{printf "%.4f", a/b}')"
  say "N=$n kernel_ms=${kms:-?} total_sum=${tot:-?} $ok results_sha=${sha:0:8} xprev=$r $(grep -o 'qmrv_ocr=[0-9] qmrv_ocd=[0-9]* qmrv_jmp=[0-9]' "$lg" | head -1)"
done
oks="$(grep -cE '^ *[0-9]+:.* ok *$' "${P}_stdout.log")"; want=$(( HI - (LO > 6 ? LO : 6) + 1 )); [[ "$want" -lt 0 ]] && want=0      # N <= 5 is printed without ok
say "lines with ok in the table: $oks of $want (N >= 6)   crunner runs without MATCH: $BAD"
rm -f "${P}_start.mark"
tar czf "${P}_logs.tar.gz" "${P}_stdout.log" "${P}_clk.csv" "${P}_sha.txt" "$SUM" "$CL" 2>/dev/null && echo "tarball: ${P}_logs.tar.gz"
[[ "$RC" == "0" && "$BAD" == "0" && "$oks" == "$want" ]]
