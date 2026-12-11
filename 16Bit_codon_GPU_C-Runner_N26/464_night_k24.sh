#!/usr/bin/env bash
# 464_night_k24.sh -- the night's run: N=24 with the candidate K (-DQMRV_KP=2 -DQMRV_ONE=0), then N=24 with the default build (463's kernel),
#   each binary run directly as the .py's -g path runs it (64 x 1120). Why: K's extra trips shrink with N on the CPU samples (N=21 1.043,
#   N=22 1.035, N=23 1.033, N=24 1.028, N=25 1.010) while a trip of K is about 0.967 x 463's -- so K may break even near N=24 and win
#   beyond. One run each, the same night, the same clock state.
# Run:  bash 464_night_k24.sh        (about 8 h 20 min: K 4 h 8 min, D 4 h 8 min; a 22 s check of K at N=21 first.)
# Out:  464_night_k24_<time>/ (logs, clk.csv, sha.txt, summary.txt)  ->  464_night_k24_<time>.tar.gz
set -u
REV=464; CU_SRC="${REV}_kernel_maxd16.cu"; D_BIN="${REV}_kernel_maxd16"; K_BIN="${REV}_kernel_maxd16_cell_K"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"; CUOBJDUMP="${CUOBJDUMP:-/usr/local/cuda/bin/cuobjdump}"; ARCH="${ARCH:-sm_86}"
K_FLAGS="-DQMRV_KP=2 -DQMRV_ONE=0"; SHA_K=650308ccbe67427f; SHA_D=93c65337e78ea439
IN21="constellations_N21_6.bin.soa_ref_361.bin.maxd14only_363.bin.sched394f.bin"; IN24="constellations_N24_7.bin.soa_ref_361.bin.d16only_415.bin.sched394f.bin"
declare -A ORACLE=([21]=314666222712 [24]=227514171973736); declare -A BINSHA=([21]="${SHA21:-aaee8e89}" [24]="${SHA24:-ca1aecec}"); declare -A INP=([21]="$IN21" [24]="$IN24")
TS="$(date +%Y%m%d_%H%M%S)"; OUT="${REV}_night_k24_${TS}"; SUM="$OUT/summary.txt"
say() { echo "$*" | tee -a "$SUM"; }
for f in "$CU_SRC" "$IN21" "$IN24"; do [[ -s "$f" ]] || { echo "no $f in this directory"; exit 1; }; done
apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr -d ' ')"; [[ -z "$apps" ]] || { echo "the GPU is in use: $apps"; exit 1; }
mkdir -p "$OUT"
sass_sha() { "$CUOBJDUMP" -sass "./$1" 2>/dev/null | python3 -c '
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
build() { rm -f "$1"; "$NVCC" -O3 -arch="$ARCH" -lineinfo $2 -o "$1" "$CU_SRC" -lcuda > "$OUT/nvcc_$1.log" 2>&1; [[ -x "$1" ]] || { say "BUILD FAILED: $1 ($(grep -i error "$OUT/nvcc_$1.log" | head -1))"; exit 1; }
  local s; s="$(sass_sha "$1")"; if [[ "$s" == "$3" ]]; then say "built $1 (SASS $s: as counted)"; else say "STOP: $1 has SASS $s, expected $3"; exit 1; fi; }
build "$K_BIN" "$K_FLAGS" "$SHA_K"
build "$D_BIN" "" "$SHA_D"
echo "time,sm_mhz,mem_mhz,power_w,temp_c,util_pct" > "$OUT/clk.csv"
( while true; do nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader,nounits 2>/dev/null; sleep 5; done ) >> "$OUT/clk.csv" 2>/dev/null &
CLK_PID=$!; trap 'kill "$CLK_PID" 2>/dev/null' EXIT
: > "$OUT/sha.txt"; FAILS=0
# run <name> <N> <binary>
run() {
  local name="$1" n="$2" bin="$3"; local lg="$OUT/${name}.log" res="/tmp/${REV}_night_${name}_results.bin" kms tot sha rc ok
  rm -f "$res"; say "start $name $(date -Is)"
  env -u NQ_REC_OUT NQ_MAX_BLOCKS=1120 NQ_BLOCK=64 NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 "./$bin" "$n" "${INP[$n]}" "$res" "${ORACLE[$n]}" > "$lg" 2>&1; rc=$?
  kms="$(grep -o 'kernel_ms=[0-9.]*' "$lg" | head -1 | cut -d= -f2)"; tot="$(grep -o 'total_sum=[0-9]*' "$lg" | head -1 | cut -d= -f2)"
  sha="-"; [[ -s "$res" ]] && sha="$(sha256sum "$res" | cut -c1-16)"; echo "$sha  $name  $res" >> "$OUT/sha.txt"; rm -f "$res"
  ok="ok"; [[ "$rc" == "0" && "$tot" == "${ORACLE[$n]}" && "${sha:0:8}" == "${BINSHA[$n]}" ]] && grep -q '\[gpu-run-correctness\] MATCH' "$lg" || { ok="NOT OK"; FAILS=$((FAILS+1)); }
  say "end   $name $(date -Is): rc=$rc kernel_ms=${kms:-?} total_sum=${tot:-?} results_sha=${sha:0:8} (expected ${BINSHA[$n]}) $ok"
  eval "MS_$name=\${kms:-0}"
}
run K21 21 "$K_BIN"
[[ "$FAILS" == "0" ]] || { say "STOP: the N=21 check of K failed"; exit 1; }
run K24 24 "$K_BIN"
run D24 24 "$D_BIN"
kill "$CLK_PID" 2>/dev/null; wait "$CLK_PID" 2>/dev/null; trap - EXIT
say "K24 / D24 = $(awk -v a="$MS_K24" -v b="$MS_D24" 'BEGIN{ if (b+0==0) print "nan"; else printf "%.4f", a/b }')   (463's N=24 of the afternoon: 14844837 ms; K24 / that = $(awk -v a="$MS_K24" 'BEGIN{printf "%.4f", a/14844837}'))"
say "failures: $FAILS"
tar czf "${OUT}.tar.gz" "$OUT" 2>/dev/null && echo "tarball: ${OUT}.tar.gz"
exit "$FAILS"
