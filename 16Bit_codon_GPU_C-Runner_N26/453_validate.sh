#!/usr/bin/env bash
# 453_validate.sh -- MEASUREMENT: why 449's save stalls the kernel. No code change; the default build is 452's kernel (production).
#
#   Three kernels from 453_kernel_maxd16.cu:
#     z   -DQMRV_CK2=0 -DQMRV_BITSH=0 -DQMRV_RPOS=0   447's kernel (SASS sha 7738e911, 806)                               HARD
#     k   -DQMRV_CK2=1 -DQMRV_BITSH=0 -DQMRV_RPOS=0   449's k: the state saved in a two-entry ring (449's binary: 0efc1ce4, 879)
#     kf  -DQMRV_CK2=5 -DQMRV_BITSH=0 -DQMRV_RPOS=0   451's kf: one saved state at a fixed place (7e0f1ef7, 872)
#   The slice: every EVERY-th record of the N=21 input (default 8: 253,161 records).
#   Plain cells: z, k, kf at 64 x 140 / 560 / 1120. Every total equals the first one                                      HARD
#   ncu W_*: z, k, kf at 64 x 1120, helper as production: scheduler, warp states, memory, compute, occupancy.
#   ncu S_*: k, then z, at 64 x 1120, no helper: SourceCounters (per instruction). Slow; a timeout is INFO.
#   An ncu cell that fails or runs out of time is INFO. The tables are read on Claude's side from the tarball.
#
#   PRE-REGISTERED:
#     P1  k is >= 3.0 x z on the slice at 64 x 1120 (449 again).   Refuted: < 2.0 x.
#     P2  k is <  2.0 x z at 64 x 140 (the cost comes with the resident threads, not with the store).   Refuted: >= 3.0 x.
#
# Run:  bash 453_validate.sh 2>&1 | tee 453_validate_stdout.log     (inside screen; 20 .. 60 minutes: the two S cells may each
#       run into NCU_TIMEOUT=25m).  NS=0 leaves the S cells out (about 10 minutes); NW=0 the W cells; GPU=0 stops after the builds.
set -u
REV=453
CU_SRC="${REV}_kernel_maxd16.cu"; PY_SRC="${REV}Py_kernel_maxd16_final.py"; CU_BIN="${REV}_kernel_maxd16"; PY_BIN="${REV}Py_kernel_maxd16_final"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"; CUOBJDUMP="${CUOBJDUMP:-/usr/local/cuda/bin/cuobjdump}"; CODON="${CODON:-codon}"; ARCH="${ARCH:-sm_86}"
GPU="${GPU:-1}"; SASS_CHECK="${SASS_CHECK:-1}"; Y2="${Y2:-1}"; Y2_RECORDS="${Y2_RECORDS:-1000}"; N22="${N22:-auto}"; CLK_INTERVAL="${CLK_INTERVAL:-2}"
EVERY="${EVERY:-8}"; SHAPES="${SHAPES:-140 560 1120}"; NCU_TIMEOUT="${NCU_TIMEOUT:-25m}"; NCU="${NCU:-$(command -v ncu 2>/dev/null || echo /usr/local/cuda/bin/ncu)}"; NW="${NW:-1}"; NS="${NS:-1}"
W_SECTIONS="${W_SECTIONS:-SchedulerStats WarpStateStats InstructionStats MemoryWorkloadAnalysis ComputeWorkloadAnalysis Occupancy LaunchStats}"
S_SECTIONS="${S_SECTIONS:-SourceCounters InstructionStats WarpStateStats}"
ZERO_FLAGS="-DQMRV_CK2=0 -DQMRV_BITSH=0 -DQMRV_RPOS=0"; TB_FLAGS="-DQMRV_CK2=2 -DQMRV_BITSH=1 -DQMRV_RPOS=1"
ENVP="NQ_MAX_BLOCKS=1120 NQ_BLOCK=64 NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128"
ORACLE21=314666222712; ORACLE22=2691008701644; SHA21=aaee8e8926b718e2; SHA22=756cffdfaf5043e6
QMRV_SHA_447=7738e911e7606793; QMRV_REAL_447=806; PP_SHA_447=ef50c4f96e24415d
QMRV_SHA_TB=0703d25f59090e28; QMRV_REAL_TB=812; PP_SHA_TB=480b4248e77204dc
declare -A ORACLE=([21]=314666222712 [22]=2691008701644 [23]=24233937684440 [24]=227514171973736)
declare -A PROD=([21]=30607.312 [22]=264589.125 [23]=2321988.500 [24]=21272504)
declare -A BINSHA=([21]=aaee8e89 [22]=756cffdf [23]=b56eeda5 [24]=ca1aecec)
declare -A REG_LO=([21]=0.965 [22]=0.955 [23]=0.950); declare -A REG_HI=([21]=0.980 [22]=0.970 [23]=0.970)
G21_447=30607.312; G22_447=264589.125
IN21_NAME="constellations_N21_6.bin.soa_ref_361.bin.maxd14only_363.bin.sched394f.bin"
IN22_NAME="constellations_N22_7.bin.soa_ref_361.bin.maxd14only_363.bin.sched394f.bin"
PASS=0; FAIL=0; HARDFAIL=0; FAILED_CHECKS=()
TS="$(date +%Y%m%d_%H%M%S)"; LOGDIR="${LOGDIR:-${REV}_validate_${TS}}"; TSV="$LOGDIR/${REV}_results.tsv"
pass() { PASS=$((PASS+1)); echo "OK    $1"; }
fail() { FAIL=$((FAIL+1)); [[ "$1" == P*_REFUTED* ]] || HARDFAIL=$((HARDFAIL+1)); FAILED_CHECKS+=("$1"); echo "FAIL  $1: $2"; }
info() { echo "INFO  $1: $2"; }
banner() { echo; echo "======================================================"; echo "$*"; echo "======================================================"; }
ratio() { awk -v a="$1" -v b="$2" 'BEGIN{ if (b+0 == 0) print "nan"; else printf "%.4f", a/b }'; }
band() { awk -v x="$1" -v lo="$2" -v hi="$3" 'BEGIN{exit !(x>=lo && x<=hi)}'; }
le() { awk -v x="$1" -v y="$2" 'BEGIN{exit !(x+0<=y+0)}'; }
field() { grep -o "$2=[0-9.]*" "$1" 2>/dev/null | head -1 | cut -d= -f2; }
summary_exit() {
  [[ -n "${CLK_PID:-}" ]] && kill "$CLK_PID" 2>/dev/null
  if [[ -d "$LOGDIR" ]]; then
    { echo "=== $REV env (post) $(date -Is) ==="; nvidia-smi 2>&1; } > "$LOGDIR/99_env_post.txt" 2>&1
    sudo -n chown -R "$(id -u):$(id -g)" "$LOGDIR" 2>/dev/null || true
    rm -rf "$LOGDIR/bins" 2>/dev/null
    for r in "$LOGDIR"/ncu/*.ncu-rep; do [[ -f "$r" && "$(stat -c %s "$r")" -gt 80000000 ]] && { echo "INFO  ncu_report_left_out_of_the_tarball: $r -> kept as ./$(basename "$r")"; mv "$r" .; }; done
    TARBALL="${LOGDIR}.tar.gz"; tar czf "$TARBALL" "$LOGDIR" 2>/dev/null && echo "tarball: $TARBALL"
  fi
  echo; echo "===== ${REV} summary ====="; echo "OK=$PASS  FAIL=$FAIL  (HARD failures: $HARDFAIL)"
  if [[ "$FAIL" -gt 0 ]]; then echo "FAILED CHECKS (a registered refutation is listed here too -- read the label):"; for c in "${FAILED_CHECKS[@]}"; do echo "  - $c"; done; exit 1; fi
  exit 0
}
hms() { awk -v k="${1:-0}" 'BEGIN{printf "%d:%02d:%04.1f", int(k/3600000), int(k/60000)%60, (k/1000)%60}'; }
locate() { for d in . ../15Bit_codon_GPU_C-Runner; do [[ -s "$d/$1" ]] && { echo "$d/$1"; return; }; done; }
# sha of a function's SASS text (447's sass_stat, the same definition), its real instruction count, and its opcode counts
sass_stat() { python3 - "$1" "$2" <<'PYEOF'
import sys,re,hashlib
out={};cur=None
for line in open(sys.argv[1],errors='replace'):
    m=re.match(r'\s*Function\s*:\s*(\S+)',line)
    if m: cur=m.group(1); out[cur]=[]; continue
    if cur is None: continue
    m=re.match(r'\s*/\*([0-9a-fA-F]+)\*/\s*(.*?);\s*(/\*.*\*/)?\s*$',line)
    if m: out[cur].append((int(m.group(1),16),m.group(2).strip()))
k=[k for k in out if sys.argv[2] in k]
if len(k)!=1: print("CANNOT_LOCATE -1"); sys.exit(0)
I=out[k[0]]
print(hashlib.sha256('\n'.join(s for _,s in I).encode()).hexdigest()[:16], sum(1 for _,s in I if not s.startswith('NOP')))
PYEOF
}
sass_ops() { python3 - "$1" "$2" <<'PYEOF'
import sys,re,collections
cur=None;c=collections.Counter()
for line in open(sys.argv[1],errors='replace'):
    m=re.match(r'\s*Function\s*:\s*(\S+)',line)
    if m: cur=m.group(1); continue
    if cur is None or sys.argv[2] not in cur: continue
    m=re.match(r'\s*/\*([0-9a-fA-F]+)\*/\s*(.*?);',line)
    if not m: continue
    s=re.sub(r'^@!?P\d\s+','',m.group(2).strip()); op=s.split()[0]
    if op=='NOP': continue
    if op.startswith('IMAD.MOV'): op='IMAD.MOV'
    elif op.startswith('IMAD.IADD'): op='IMAD.IADD'
    elif op.startswith('IMAD'): op='IMAD'
    elif op.startswith('SHF'): op='SHF'
    elif op.startswith('LOP3'): op='LOP3'
    elif op.startswith('LDL'): op='LDL'
    elif op.startswith('FLO'): op='FLO'
    elif op.startswith('STL'): op='STL'
    elif op.startswith('ISETP'): op='ISETP'
    c[op]+=1
print(' '.join('%s=%d'%(k,c[k]) for k in ('IADD3','IMAD.IADD','IMAD','IMAD.MOV','SHF','LOP3','FLO','POPC','SEL','LDL','STL','ISETP','BRA')))
PYEOF
}
ops_delta() { python3 - "$1" "$2" <<'PYEOF'
import sys
a=dict(x.split('=') for x in sys.argv[1].split()); b=dict(x.split('=') for x in sys.argv[2].split())
w={'IADD3':1.0,'IMAD.IADD':0.6,'IMAD':0.6,'IMAD.MOV':0.25,'SHF':1.0,'LOP3':1.0,'FLO':1.0,'POPC':1.0,'SEL':1.0,'ISETP':0.1,'BRA':0.1}
d=[(k,int(b[k])-int(a[k])) for k in a if int(b[k])!=int(a[k])]
print(' '.join('%s%+d'%x for x in d) or 'none', '| static weight %+.2f'%sum(w.get(k,0)*v for k,v in d))
PYEOF
}



banner "453: static"
for f in "$CU_SRC" "$PY_SRC"; do [[ -s "$f" ]] && pass "file_present[$f]" || { fail "file_present[$f]" "missing"; summary_exit; }; done
INP21="$(locate "$IN21_NAME")"
[[ -n "$INP21" ]] && pass "input_located[N=21] $INP21" || { fail "input_located[N=21]" "$IN21_NAME not found"; summary_exit; }
grep -q '^REV_TAG:str="453"' "$PY_SRC" && pass "source_rev_tag_is_453" || fail "source_rev_tag_is_453" "REV_TAG is not 453"
grep -q 'CRunnerEntry(17,"./453_kernel_maxd16","NQ_BLOCK=64 NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 "' "$PY_SRC" && pass "source_table_entry_453_binary" || fail "source_table_entry_453_binary" "the maxd17 entry does not name ./453_kernel_maxd16"
grep -q '^## 453' "$PY_SRC" && pass "py_revision_note_present" || fail "py_revision_note_present" "no '## 453 ...' block in the docstring"
grep -q 'rev453' "$CU_SRC" && pass "cu_header_note_present" || fail "cu_header_note_present" "no rev453 note"
ppsha() { gcc -E -P -x c "$@" "$CU_SRC" 2>/dev/null | awk '/^static uint64_t process_queue_mrv\(/{f=1} f{print} f&&/^}/{exit}' | sha256sum | cut -c1-16; }
PP="$(ppsha)"; PZ="$(ppsha $ZERO_FLAGS)"
[[ "$PP" == "$PP_SHA_TB" ]] && pass "cu_default_search_text_is_452s (sha $PP)" || { fail "cu_default_search_text_is_452s" "sha $PP, 452 is $PP_SHA_TB"; summary_exit; }
[[ "$PZ" == "$PP_SHA_447" ]] && pass "cu_three_zeros_search_text_is_447s (sha $PZ)" || { fail "cu_three_zeros_search_text_is_447s" "sha $PZ"; summary_exit; }
[[ "$HARDFAIL" -gt 0 ]] && summary_exit
mkdir -p "$LOGDIR/sass" "$LOGDIR/bins" "$LOGDIR/ncu"; pass "logdir_created[$LOGDIR]"
{ echo "=== $REV env (pre) $(date -Is) ==="; nvidia-smi 2>&1; "$NVCC" --version 2>&1; "$NCU" --version 2>&1 | head -3; } > "$LOGDIR/00_env_pre.txt" 2>&1

banner "Building"
rm -f "$CU_BIN"; "$NVCC" -O3 -arch="$ARCH" -lineinfo -Xptxas -v -o "$CU_BIN" "$CU_SRC" -lcuda > "$LOGDIR/05_nvcc_${REV}.log" 2>&1
[[ -x "$CU_BIN" ]] && pass "nvcc_build[$CU_BIN]" || { fail "nvcc_build[$CU_BIN]" "$(grep -i error "$LOGDIR/05_nvcc_${REV}.log" | head -3)"; summary_exit; }
"$CUOBJDUMP" -sass "./$CU_BIN" > "$LOGDIR/sass/${CU_BIN}.txt" 2>&1
read -r D_SHA D_REAL <<< "$(sass_stat "$LOGDIR/sass/${CU_BIN}.txt" kernel_qmrv_gpu)"
if [[ "$SASS_CHECK" != "1" ]]; then info "S9" "not checked: sha $D_SHA real $D_REAL"
elif [[ "$D_SHA" == "$QMRV_SHA_TB" && "$D_REAL" == "$QMRV_REAL_TB" ]]; then pass "S9_default_qmrv_sass_is_452s (sha $D_SHA, real $D_REAL: the production kernel)"
else fail "S9_default_qmrv_sass_differs_from_452" "sha $D_SHA real $D_REAL, recorded $QMRV_SHA_TB / $QMRV_REAL_TB"; summary_exit; fi
if [[ -s rev386_validation_helpers.py ]]; then rm -f "$PY_BIN"; "$CODON" build -release "$PY_SRC" > "$LOGDIR/06_codon_${REV}.log" 2>&1
  [[ -x "$PY_BIN" ]] && pass "CB_codon_build[$PY_BIN]" || fail "CB_codon_build" "$(tail -2 "$LOGDIR/06_codon_${REV}.log")"
else info "CB_codon_build" "skipped (rev386_validation_helpers.py not here)"; fi
vflags() { case "$1" in z) echo "$ZERO_FLAGS";; k) echo "-DQMRV_CK2=1 -DQMRV_BITSH=0 -DQMRV_RPOS=0";; kf) echo "-DQMRV_CK2=5 -DQMRV_BITSH=0 -DQMRV_RPOS=0";; esac; }
declare -A WANT=([z]="7738e911e7606793:806" [k]="0efc1ce4686146f9:879" [kf]="7e0f1ef714a0a532:872")
for v in z k kf; do
  VB="${CU_BIN}_$v"; rm -f "$VB"; "$NVCC" -O3 -arch="$ARCH" -lineinfo -Xptxas -v $(vflags "$v") -o "$VB" "$CU_SRC" -lcuda > "$LOGDIR/05_nvcc_${REV}_$v.log" 2>&1
  [[ -x "$VB" ]] || { fail "V_build[$VB]" "$(grep -i error "$LOGDIR/05_nvcc_${REV}_$v.log" | head -2)"; summary_exit; }
  "$CUOBJDUMP" -sass "./$VB" > "$LOGDIR/sass/${VB}.txt" 2>&1
  read -r V_SHA V_REAL <<< "$(sass_stat "$LOGDIR/sass/${VB}.txt" kernel_qmrv_gpu)"
  FR="$(grep -A2 'Function properties for _Z15kernel_qmrv_gpu' "$LOGDIR/05_nvcc_${REV}_$v.log" | tr '\n' ' ' | grep -o '[0-9]* bytes stack frame, [0-9]* bytes spill stores.*Used [0-9]* registers' | sed 's/, [0-9]* bytes spill loads ptxas info *: /, /')"
  if [[ "$V_SHA:$V_REAL" == "${WANT[$v]}" ]]; then pass "V_build[$v] $(vflags "$v") : the binary measured before (sha $V_SHA, real $V_REAL; $FR)"
  elif [[ "$v" == "z" && "$SASS_CHECK" == "1" ]]; then fail "V_build[z]_is_not_447s_kernel" "sha $V_SHA real $V_REAL, recorded ${WANT[z]}"; summary_exit
  else info "V_build[$v]" "sha $V_SHA real $V_REAL, the binary measured before was ${WANT[$v]} (the same source rule, another text; $FR)"; fi
done
if [[ "$GPU" != "1" ]]; then info "GPU" "GPU=0: stopping after the builds"; summary_exit; fi

banner "The slice: every ${EVERY}-th record of the N=21 input"
SL="$LOGDIR/bins/slice_N21_every${EVERY}.bin"
python3 - "$INP21" "$SL" "$EVERY" <<'PYEOF'
import sys
src, dst, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
d = open(src, 'rb').read(); n = len(d) // 28
with open(dst, 'wb') as f:
    for i in range(0, n, k): f.write(d[28 * i: 28 * i + 28])
PYEOF
SLN=$(( $(stat -c %s "$SL" 2>/dev/null || echo 0) / 28 )); [[ "$SLN" -gt 0 ]] && pass "slice_built[$SLN records]" || { fail "slice_built" "no slice"; summary_exit; }

printf 'cell\tbinary\tshape\tkernel_ms\ttotal_sum\tpower_w\tsm_mhz\tnote\n' > "$TSV"
gpu_empty() { local apps; apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr -d ' ')"; [[ -z "$apps" ]] || { fail "$1_gpu_empty_before" "compute process(es) present: $apps"; return 1; }; }
power_of() { python3 - "$1" <<'PYEOF'
import sys
p=[]
for l in open(sys.argv[1]).read().split('\n')[1:]:
    c=l.split(',')
    try:
        if len(c)>=6 and float(c[5])>50: p.append((float(c[3]),float(c[1])))
    except ValueError: pass
print("0 0" if len(p)<2 else "%.0f %.0f"%(sum(w for w,_ in p)/len(p), sum(c for _,c in p)/len(p)))
PYEOF
}
declare -A KMS; D_TOT=""
run_cell() { # TAG VARIANT MB
  local tag="$1" v="$2" mb="$3" lg="$LOGDIR/cell_$1.log" out="$LOGDIR/bins/$1_results.bin"
  gpu_empty "$tag" || return 1
  echo "time,sm_mhz,mem_mhz,power_w,temp_c,util_pct" > "$LOGDIR/clk_${tag}.tsv"
  ( while true; do nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader,nounits 2>/dev/null; sleep 1; done ) >> "$LOGDIR/clk_${tag}.tsv" 2>/dev/null &
  local clkpid=$!
  env -u NQ_PAD_MB -u NQ_CARVEOUT -u NQ_EXTRA_CTX -u NQ_LAYOUT -u NQ_REC_OUT NQ_BLOCK=64 NQ_MAX_BLOCKS="$mb" NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 \
    timeout --signal=TERM --kill-after=60s 20m "./${CU_BIN}_$v" 21 "$SL" "$out" > "$lg" 2>&1; local rc=$?
  kill "$clkpid" 2>/dev/null; wait "$clkpid" 2>/dev/null || true
  local kms tot pw mhz; kms="$(field "$lg" kernel_ms)"; tot="$(field "$lg" total_sum)"; rm -f "$out"
  read -r pw mhz <<< "$(power_of "$LOGDIR/clk_${tag}.tsv")"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t-\n' "$tag" "$v" "64x${mb}" "${kms:-?}" "${tot:-?}" "$pw" "$mhz" >> "$TSV"
  [[ -z "$D_TOT" && -n "$tot" ]] && D_TOT="$tot"
  if [[ "$rc" == "0" && -n "$kms" && "$tot" == "$D_TOT" ]] && grep -q "\[gpu-config\] BLOCK=64 MAX_BLOCKS=${mb} " "$lg"; then KMS[$tag]="$kms"; pass "$tag [$v, 64x${mb}] kernel_ms=$kms total_sum=$tot | ${pw} W, SM ${mhz} MHz"
  else fail "$tag" "rc=$rc total_sum=${tot:-?} (the slice's is ${D_TOT:-?}) ($(tail -1 "$lg" | cut -c1-140))"; return 1; fi
}
banner "Plain cells: z, k, kf at 64 x { $SHAPES }"
for mb in $SHAPES; do for v in z k kf; do run_cell "${v}_${mb}" "$v" "$mb" || summary_exit; done; done
for mb in $SHAPES; do info "ratio[64x${mb}]" "k = $(ratio "${KMS[k_${mb}]}" "${KMS[z_${mb}]}") x z ; kf = $(ratio "${KMS[kf_${mb}]}" "${KMS[z_${mb}]}") x z   (z ${KMS[z_${mb}]} ms)"; done
if [[ -n "${KMS[k_1120]:-}" ]]; then r="$(ratio "${KMS[k_1120]}" "${KMS[z_1120]}")"
  if le 3.0 "$r"; then pass "P1_k_ge_3x_at_64x1120 ($r)"; elif le "$r" 2.0; then fail "P1_REFUTED_k_at_64x1120" "$r < 2.0: 449's stall is not on this slice"; else info "P1" "k = $r x z at 64x1120, between 2.0 and 3.0"; fi; fi
if [[ -n "${KMS[k_140]:-}" ]]; then r="$(ratio "${KMS[k_140]}" "${KMS[z_140]}")"
  if le "$r" 2.0; then pass "P2_k_lt_2x_at_64x140 ($r: the cost comes with the resident threads)"; elif le 3.0 "$r"; then fail "P2_REFUTED_k_at_64x140" "$r >= 3.0: the store costs whatever the number of threads"; else info "P2" "k = $r x z at 64x140, between 2.0 and 3.0"; fi; fi

if [[ "$NW" != "1" && "$NS" != "1" ]]; then info "ncu" "left out (NW=0 NS=0)"; summary_exit; fi
if sudo -n true 2>/dev/null; then pass "sudo_n_true (ncu runs as root here)"; else info "sudo_n_true" "sudo -n does not work: run 'sudo true' once in this shell and start again for the ncu cells"; summary_exit; fi
if [[ -x "$NCU" ]] || command -v "$NCU" >/dev/null 2>&1; then pass "ncu_found[$NCU] $("$NCU" --version 2>&1 | grep -io 'version [0-9.]*' | head -1)"; else info "ncu_found" "no ncu at '$NCU' (set NCU=/path/to/ncu)"; summary_exit; fi
NCU="$(command -v "$NCU" 2>/dev/null || echo "$NCU")"
ncu_cell() { # TAG VARIANT HELPER "SECTIONS" SOURCE(0/1)
  local tag="$1" v="$2" helper="$3" secs="$4" lg="$LOGDIR/ncu/${1}_run.log" rep="$LOGDIR/ncu/${REV}_$1" out="$LOGDIR/bins/$1_results.bin" s args=()
  gpu_empty "$tag" || return 1
  for s in $secs; do args+=(--section "$s"); done
  local t0; t0=$(date +%s)
  sudo -n env NQ_BLOCK=64 NQ_MAX_BLOCKS=1120 NQ_LOGIC=qmrv NQ_HELPER_CTX="$helper" NQ_HELPER_MB=128 \
    timeout --signal=TERM --kill-after=60s "$NCU_TIMEOUT" "$NCU" --launch-count 1 "${args[@]}" -f -o "$rep" "./${CU_BIN}_$v" 21 "$SL" "$out" > "$lg" 2>&1; local rc=$?
  local wall=$(( $(date +%s) - t0 )) tot; tot="$(field "$lg" total_sum)"
  sudo -n rm -f "$out" 2>/dev/null
  printf '%s\t%s\t64x1120\t%s\t%s\t-\t-\tncu helper=%s %s s\n' "$tag" "$v" "$(field "$lg" kernel_ms)" "${tot:-?}" "$helper" "$wall" >> "$TSV"
  if [[ "$rc" != "0" || ! -s "$rep.ncu-rep" ]]; then info "${tag}_ncu_did_not_finish" "rc=$rc after ${wall} s ($(grep -m1 -i 'error' "$lg" | cut -c1-160)$([[ "$rc" == "124" ]] && echo " TIMEOUT $NCU_TIMEOUT"))"; return 1; fi
  if [[ "$tot" != "$D_TOT" ]]; then fail "${tag}_total_under_ncu" "total_sum=${tot:-?}, the slice's is $D_TOT"; return 1; fi
  pass "$tag [ncu, $v, 64x1120, helper=$helper, ${wall} s] total_sum == the plain run's; report $(stat -c %s "$rep.ncu-rep") bytes"
  sudo -n chown "$(id -u):$(id -g)" "$rep.ncu-rep" "$lg" 2>/dev/null || true
  "$NCU" --import "$rep.ncu-rep" --print-details all > "$LOGDIR/ncu/${tag}_details.txt" 2>&1
  "$NCU" --import "$rep.ncu-rep" --page raw --csv > "$LOGDIR/ncu/${tag}_raw.csv" 2>&1
  if [[ "${5:-0}" == "1" ]]; then
    "$NCU" --import "$rep.ncu-rep" --page source --csv > "$LOGDIR/ncu/${tag}_source.csv" 2>&1
    "$NCU" --import "$rep.ncu-rep" --page source --print-source cuda,sass --csv > "$LOGDIR/ncu/${tag}_source_cuda_sass.csv" 2>&1
  fi
  return 0
}
if [[ "$NW" == "1" ]]; then
  banner "ncu W: z, k, kf at 64x1120, helper as production. Sections: $W_SECTIONS"
  for v in z k kf; do
    ncu_cell "W_$v" "$v" 1 "$W_SECTIONS" 0 || { [[ "$HARDFAIL" -eq 0 ]] && { info "W_${v}_retry" "once more without the helper context"; ncu_cell "W_$v" "$v" 0 "$W_SECTIONS" 0; }; }
    [[ -s "$LOGDIR/ncu/W_${v}_details.txt" ]] && { echo "      --- $v ---"; grep -iE 'Eligible|Issued Warp|Stall|Local Load|Local Store|Hit Rate|L1|L2|Mem Busy|Max Bandwidth|Pipe|ALU|LSU|Executed Ipc|Throttle' "$LOGDIR/ncu/W_${v}_details.txt" | sed 's/^ */      /' | head -40; }
  done
fi
if [[ "$NS" == "1" ]]; then
  banner "ncu S: k, then z, at 64x1120, no helper, per instruction. Sections: $S_SECTIONS"
  for v in k z; do ncu_cell "S_$v" "$v" 0 "$S_SECTIONS" 1 || true; done
fi
info "ADOPTION" "none here: 453 is a measurement. 452 stays the production"
summary_exit
