#!/usr/bin/env bash
# 466_g5_24_run.sh -- the night's run: ./466Py_kernel_maxd16_final -g 5 24 with the clock recorded, the recorder stopped when the run ends,
#   the sha of every results.bin, a summary a line an N, and one tarball. Nothing is built: the binaries are those 466_validate.sh left.
# Run:  bash 466_g5_24_run.sh          (about 4 h 45 min; N=24 about 4 h 5 min.  LO=5 HI=24 are the defaults.)
# Out:  466_g5_24_stdout.log, 466_g5_24_clk.csv, 466_g5_24_sha.txt, 466_g5_24_summary.txt, 466_crunner_logs/  ->  466_g5_24_logs.tar.gz
set -u
REV=466; PY_BIN="${REV}Py_kernel_maxd16_final"; CU_BIN="${REV}_kernel_maxd16"; LO="${LO:-5}"; HI="${HI:-24}"
CUOBJDUMP="${CUOBJDUMP:-/usr/local/cuda/bin/cuobjdump}"; SASS_WANT="${SASS_WANT:-e806f2598c35f1e1}"; CLK_INTERVAL="${CLK_INTERVAL:-5}"
P="${REV}_g${LO}_${HI}"; CL="${REV}_crunner_logs"; TS="$(date +%Y%m%d_%H%M%S)"; SUM="${P}_summary.txt"
declare -A WAS=([19]=398.732 [20]=2875.699 [21]=22261.240 [22]=188578.906 [23]=1636390.625 [24]=14844837)      # 463's production values
for f in "$PY_BIN" "$CU_BIN"; do [[ -x "./$f" ]] || { echo "no ./$f here: run 466_validate.sh first (it builds both)"; exit 1; }; done
apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr -d ' ')"; [[ -z "$apps" ]] || { echo "the GPU is in use: $apps"; exit 1; }
# the kernel that -g will run must be 466's default build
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
[[ "$s" == "$SASS_WANT" ]] || { echo "STOP: ./$CU_BIN has SASS '${s:-?}', 466's default build is $SASS_WANT (rebuild with 466_validate.sh, or SASS_WANT=... to override)"; exit 1; }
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
  say "N=$n kernel_ms=${kms:-?} total_sum=${tot:-?} $ok results_sha=${sha:0:8} x463=$r $(grep -o 'qmrv_ocr=[0-9] qmrv_ocd=[0-9]*' "$lg" | head -1)"
done
oks="$(grep -cE '^ *[0-9]+:.* ok *$' "${P}_stdout.log")"; say "lines with ok in the table: $oks of $(( HI - LO + 1 ))   crunner runs without MATCH: $BAD"
rm -f "${P}_start.mark"
tar czf "${P}_logs.tar.gz" "${P}_stdout.log" "${P}_clk.csv" "${P}_sha.txt" "$SUM" "$CL" 2>/dev/null && echo "tarball: ${P}_logs.tar.gz"
[[ "$RC" == "0" && "$BAD" == "0" ]]
