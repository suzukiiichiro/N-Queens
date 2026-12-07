#!/usr/bin/env bash
# 454_validate.sh -- MEASUREMENT: what "a column offered by exactly one row goes to that row" (QMRV_FSC) costs and gives. The default
#   build is 452's kernel (production); nothing is adopted here.
#
#   Four kernels from 454_kernel_maxd16.cu:
#     (default)          452's kernel: search text sha 480b4248e77204dc, SASS sha 0703d25f, 812                               HARD
#     f1  -DQMRV_FSC=1   the row evaluation also keeps twice (one instruction a row). The default's search, trip for trip.
#     f2  -DQMRV_FSC=2   f1, and the alive rows as a mask of their pos (next queen, commit, every popped frame). The default's search.
#     f3  -DQMRV_FSC=3   f2, and the rule. A smaller tree (CPU: trips about 0.87 x), the same result for every record.
#   ORDER: static -> nvcc default (S9) -> the three variants (SASS, frame, static weight against the default) -> CPU: per-record
#   results of f1 / f2 / f3 == the default's on the first Y2_RECORDS records of N=21 (HARD), trips of f3 against the default on
#   every 4000th record -> GPU cells, N=21, 64 x 1120, helper as production: A21 (default), F1, F2, F3, A21b (default again).
#   HARD at every cell: the oracle, MATCH, 64 x 1120, the results.bin sha == production's (aaee8e89).
#
#   PRE-REGISTERED (against A21 of this run):
#     P1  F1 is 1.03 .. 1.05 x (ruler: twice = + 8 of 186 -> 1.043).        Refuted: < 1.02 or > 1.07.
#     P2  F2 is 1.06 .. 1.09 x (+ 14 -> 1.075).                             Refuted: < 1.04 or > 1.11.
#     P3  F3 is 0.98 .. 1.03 x (trips 0.867 x a trip 1.158 -> 1.004).       Refuted: > 1.05.
#     B   = F3 - (F2 - F1) - 0.013: what a build that keeps the rows by pos would take. <= 0.97 -> it is worth writing (455).
#
# Run:  bash 454_validate.sh 2>&1 | tee 454_validate_stdout.log        (about 10 minutes; GPU=0 stops after the builds and the CPU part)
set -u
REV=454
CU_SRC="${REV}_kernel_maxd16.cu"; PY_SRC="${REV}Py_kernel_maxd16_final.py"; CU_BIN="${REV}_kernel_maxd16"; PY_BIN="${REV}Py_kernel_maxd16_final"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"; CUOBJDUMP="${CUOBJDUMP:-/usr/local/cuda/bin/cuobjdump}"; CODON="${CODON:-codon}"; ARCH="${ARCH:-sm_86}"
GPU="${GPU:-1}"; SASS_CHECK="${SASS_CHECK:-1}"; Y2="${Y2:-1}"; Y2_RECORDS="${Y2_RECORDS:-1000}"; STATS_EVERY="${STATS_EVERY:-4000}"
ZERO_FLAGS="-DQMRV_CK2=0 -DQMRV_BITSH=0 -DQMRV_RPOS=0"
ORACLE21=314666222712; SHA21="${SHA21:-aaee8e89}"
QMRV_SHA_447=7738e911e7606793; QMRV_REAL_447=806; PP_SHA_447=ef50c4f96e24415d
QMRV_SHA_TB=0703d25f59090e28; QMRV_REAL_TB=812; PP_SHA_TB=480b4248e77204dc
PROD21=29916.008
IN21_NAME="constellations_N21_6.bin.soa_ref_361.bin.maxd14only_363.bin.sched394f.bin"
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
    rm -rf "$LOGDIR/bins" 2>/dev/null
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

banner "454: static"
for f in "$CU_SRC" "$PY_SRC"; do [[ -s "$f" ]] && pass "file_present[$f]" || { fail "file_present[$f]" "missing"; summary_exit; }; done
INP21="$(locate "$IN21_NAME")"
[[ -n "$INP21" ]] && pass "input_located[N=21] $INP21" || { fail "input_located[N=21]" "$IN21_NAME not found"; summary_exit; }
grep -q '^REV_TAG:str="454"' "$PY_SRC" && pass "source_rev_tag_is_454" || fail "source_rev_tag_is_454" "REV_TAG is not 454"
grep -q 'CRunnerEntry(17,"./454_kernel_maxd16","NQ_BLOCK=64 NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 "' "$PY_SRC" && pass "source_table_entry_454_binary" || fail "source_table_entry_454_binary" "the maxd17 entry does not name ./454_kernel_maxd16"
grep -q '^## 454' "$PY_SRC" && pass "py_revision_note_present" || fail "py_revision_note_present" "no '## 454 ...' block in the docstring"
grep -q 'rev454' "$CU_SRC" && pass "cu_header_note_present" || fail "cu_header_note_present" "no rev454 note"
ppsha() { gcc -E -P -x c "$@" "$CU_SRC" 2>/dev/null | awk '/^static uint64_t process_queue_mrv\(/{f=1} f{print} f&&/^}/{exit}' | sha256sum | cut -c1-16; }
PP="$(ppsha)"; PZ="$(ppsha $ZERO_FLAGS)"
[[ "$PP" == "$PP_SHA_TB" ]] && pass "cu_default_search_text_is_452s (sha $PP)" || { fail "cu_default_search_text_is_452s" "sha $PP, 452 is $PP_SHA_TB"; summary_exit; }
[[ "$PZ" == "$PP_SHA_447" ]] && pass "cu_three_zeros_search_text_is_447s (sha $PZ)" || { fail "cu_three_zeros_search_text_is_447s" "sha $PZ"; summary_exit; }
grep -q '^#define QMRV_FSC 0 ' "$CU_SRC" && pass "cu_default_is_FSC_0" || fail "cu_default_is_FSC_0" "the default of QMRV_FSC"
P1T="$(ppsha -DQMRV_FSC=1)"; P3T="$(ppsha -DQMRV_FSC=3)"
[[ "$P1T" != "$PP" && "$P3T" != "$P1T" ]] && pass "cu_variants_change_the_search_text (f1 $P1T, f3 $P3T)" || fail "cu_variants_text" "f1 $P1T f3 $P3T default $PP"
[[ "$HARDFAIL" -gt 0 ]] && summary_exit
mkdir -p "$LOGDIR/sass" "$LOGDIR/bins"; pass "logdir_created[$LOGDIR]"
{ echo "=== $REV env (pre) $(date -Is) ==="; nvidia-smi 2>&1; "$NVCC" --version 2>&1; } > "$LOGDIR/00_env_pre.txt" 2>&1

banner "Building"
rm -f "$CU_BIN"; "$NVCC" -O3 -arch="$ARCH" -lineinfo -Xptxas -v -o "$CU_BIN" "$CU_SRC" -lcuda > "$LOGDIR/05_nvcc_${REV}.log" 2>&1
[[ -x "$CU_BIN" ]] && pass "nvcc_build[$CU_BIN]" || { fail "nvcc_build[$CU_BIN]" "$(grep -i error "$LOGDIR/05_nvcc_${REV}.log" | head -3)"; summary_exit; }
"$CUOBJDUMP" -sass "./$CU_BIN" > "$LOGDIR/sass/${CU_BIN}.txt" 2>&1
read -r D_SHA D_REAL <<< "$(sass_stat "$LOGDIR/sass/${CU_BIN}.txt" kernel_qmrv_gpu)"
D_OPS="$(sass_ops "$LOGDIR/sass/${CU_BIN}.txt" kernel_qmrv_gpu)"
if [[ "$SASS_CHECK" != "1" ]]; then info "S9" "not checked: sha $D_SHA real $D_REAL"
elif [[ "$D_SHA" == "$QMRV_SHA_TB" && "$D_REAL" == "$QMRV_REAL_TB" ]]; then pass "S9_default_qmrv_sass_is_452s (sha $D_SHA, real $D_REAL: the production kernel)"
else fail "S9_default_qmrv_sass_differs_from_452" "sha $D_SHA real $D_REAL, recorded $QMRV_SHA_TB / $QMRV_REAL_TB"; summary_exit; fi
if [[ -s rev386_validation_helpers.py ]]; then rm -f "$PY_BIN"; "$CODON" build -release "$PY_SRC" > "$LOGDIR/06_codon_${REV}.log" 2>&1
  [[ -x "$PY_BIN" ]] && pass "CB_codon_build[$PY_BIN]" || fail "CB_codon_build" "$(tail -2 "$LOGDIR/06_codon_${REV}.log")"
else info "CB_codon_build" "skipped (rev386_validation_helpers.py not here)"; fi
for v in f1 f2 f3; do
  VB="${CU_BIN}_$v"; rm -f "$VB"; "$NVCC" -O3 -arch="$ARCH" -lineinfo -Xptxas -v -DQMRV_FSC="${v#f}" -o "$VB" "$CU_SRC" -lcuda > "$LOGDIR/05_nvcc_${REV}_$v.log" 2>&1
  [[ -x "$VB" ]] || { fail "V_build[$VB]" "$(grep -i error "$LOGDIR/05_nvcc_${REV}_$v.log" | head -2)"; summary_exit; }
  "$CUOBJDUMP" -sass "./$VB" > "$LOGDIR/sass/${VB}.txt" 2>&1
  read -r V_SHA V_REAL <<< "$(sass_stat "$LOGDIR/sass/${VB}.txt" kernel_qmrv_gpu)"
  V_OPS="$(sass_ops "$LOGDIR/sass/${VB}.txt" kernel_qmrv_gpu)"
  FR="$(grep -A2 'Function properties for _Z15kernel_qmrv_gpu' "$LOGDIR/05_nvcc_${REV}_$v.log" | tr '\n' ' ' | grep -o '[0-9]* bytes stack frame, [0-9]* bytes spill stores.*Used [0-9]* registers' | sed 's/, [0-9]* bytes spill loads ptxas info *: /, /')"
  BREV="$(awk '/Function : .*kernel_qmrv_gpu/{f=1;next} /Function : /{f=0} f' "$LOGDIR/sass/${VB}.txt" | grep -c 'BREV')"
  if [[ "$V_SHA" == "$D_SHA" ]]; then fail "V_build[$v]_is_the_default_kernel" "sha $V_SHA: the compiler dropped the variant's code"
  else pass "V_build[$v] -DQMRV_FSC=${v#f}: sha $V_SHA, real $V_REAL (default $D_REAL); $FR; BREV x $BREV"; fi
  info "V_static[$v]" "against the default: $(ops_delta "$D_OPS" "$V_OPS")"
  echo "$FR" | grep -q '^112 bytes stack frame, 0 bytes spill' && pass "V_frame[$v]_112B_no_spill" || info "V_frame[$v]" "NOT 112 B / 0 spill: $FR"
done

banner "CPU: per-record results and trips"
if [[ "$Y2" == "1" ]]; then
  : > "$LOGDIR/07_gcc.log"
  for v in d f1 f2 f3; do fl=""; [[ "$v" != "d" ]] && fl="-DQMRV_FSC=${v#f}"
    gcc -O2 -fopenmp -x c $fl -o "$LOGDIR/bins/cpu_$v" "$CU_SRC" -lm >> "$LOGDIR/07_gcc.log" 2>&1
    NQ_LOGIC=qmrv "$LOGDIR/bins/cpu_$v" 21 "$INP21" "$LOGDIR/bins/y_$v.bin" "$Y2_RECORDS" > "$LOGDIR/y2_$v.log" 2>&1
  done
  for v in f1 f2 f3; do
    if [[ -s "$LOGDIR/bins/y_d.bin" ]] && cmp -s "$LOGDIR/bins/y_d.bin" "$LOGDIR/bins/y_$v.bin"; then pass "Y2_cpu_${v}_equals_default_per_record (first $Y2_RECORDS records of N=21, total_sum=$(field "$LOGDIR/y2_$v.log" total_sum))"
    else fail "Y2_cpu_${v}_vs_default" "the per-record outputs differ ($(grep -m1 'QMRV-FSC' "$LOGDIR/y2_$v.log" | cut -c1-120)) ($LOGDIR/y2_*.log)"; summary_exit; fi
  done
  SLS="$LOGDIR/bins/slice_N21_every${STATS_EVERY}.bin"
  python3 - "$INP21" "$SLS" "$STATS_EVERY" <<'PYEOF'
import sys
src, dst, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
d = open(src, 'rb').read(); n = len(d) // 28
with open(dst, 'wb') as f:
    for i in range(0, n, k): f.write(d[28 * i: 28 * i + 28])
PYEOF
  gcc -O2 -x c -DQMRV_STATS -o "$LOGDIR/bins/cpu_sd" "$CU_SRC" -lm >> "$LOGDIR/07_gcc.log" 2>&1; gcc -O2 -x c -DQMRV_STATS -DQMRV_FSC=3 -o "$LOGDIR/bins/cpu_s3" "$CU_SRC" -lm >> "$LOGDIR/07_gcc.log" 2>&1
  NQ_LOGIC=qmrv "$LOGDIR/bins/cpu_sd" 21 "$SLS" "$LOGDIR/bins/s_d.bin" > "$LOGDIR/stats_d.log" 2>&1 &
  NQ_LOGIC=qmrv "$LOGDIR/bins/cpu_s3" 21 "$SLS" "$LOGDIR/bins/s_3.bin" > "$LOGDIR/stats_f3.log" 2>&1 &
  wait
  T_D="$(field "$LOGDIR/stats_d.log" trips)"; T_3="$(field "$LOGDIR/stats_f3.log" trips)"; TR="$(ratio "${T_3:-0}" "${T_D:-0}")"
  if [[ -n "$T_D" && -n "$T_3" ]] && cmp -s "$LOGDIR/bins/s_d.bin" "$LOGDIR/bins/s_3.bin"; then pass "ST_cpu_f3_equals_default_per_record (every ${STATS_EVERY}-th record of N=21); trips $T_3 / $T_D = $TR (454's model: 0.867)"
  else fail "ST_cpu_f3_on_the_slice" "trips ${T_3:-?} / ${T_D:-?}, or the per-record outputs differ ($LOGDIR/stats_*.log)"; summary_exit; fi
else info "Y2" "left out (Y2=0)"; TR=""; fi
if [[ "$GPU" != "1" ]]; then info "GPU" "GPU=0: stopping before the cells"; summary_exit; fi

printf 'cell\tbinary\tkernel_ms\ttotal_sum\tresults_sha\tpower_w\tsm_mhz\tover_A21\n' > "$TSV"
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
declare -A KMS
run_cell() { # TAG BINARY
  local tag="$1" bin="$2" lg="$LOGDIR/cell_$1.log" out="$LOGDIR/bins/$1_results.bin"
  gpu_empty "$tag" || return 1
  echo "time,sm_mhz,mem_mhz,power_w,temp_c,util_pct" > "$LOGDIR/clk_${tag}.tsv"
  ( while true; do nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader,nounits 2>/dev/null; sleep 1; done ) >> "$LOGDIR/clk_${tag}.tsv" 2>/dev/null &
  local clkpid=$!
  env -u NQ_PAD_MB -u NQ_CARVEOUT -u NQ_EXTRA_CTX -u NQ_LAYOUT -u NQ_REC_OUT NQ_BLOCK=64 NQ_MAX_BLOCKS=1120 NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 \
    timeout --signal=TERM --kill-after=60s 10m "./$bin" 21 "$INP21" "$out" "$ORACLE21" > "$lg" 2>&1; local rc=$?
  kill "$clkpid" 2>/dev/null; wait "$clkpid" 2>/dev/null || true
  local kms tot pw mhz sha="-"; kms="$(field "$lg" kernel_ms)"; tot="$(field "$lg" total_sum)"
  [[ -s "$out" ]] && sha="$(sha256sum "$out" | cut -c1-8)"; rm -f "$out"
  read -r pw mhz <<< "$(power_of "$LOGDIR/clk_${tag}.tsv")"
  local r="-"; [[ -n "${KMS[A21]:-}" && -n "$kms" ]] && r="$(ratio "$kms" "${KMS[A21]}")"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$tag" "$bin" "${kms:-?}" "${tot:-?}" "$sha" "$pw" "$mhz" "$r" >> "$TSV"
  if [[ "$rc" == "0" && -n "$kms" && "$tot" == "$ORACLE21" ]] && grep -q '\[gpu-run-correctness\] MATCH' "$lg" && grep -q '\[gpu-config\] BLOCK=64 MAX_BLOCKS=1120 ' "$lg" && grep -q '\[gpu-logic\].*logic=qmrv ' "$lg"; then
    KMS[$tag]="$kms"; pass "$tag [$bin, N=21, 64x1120] kernel_ms=$kms total_sum=$tot MATCH | ${pw} W, SM ${mhz} MHz$([[ "$r" != "-" ]] && echo " | $r x A21")"
  else fail "$tag" "rc=$rc total_sum=${tot:-?} (oracle $ORACLE21), kernel_ms=${kms:-?}, or the log lacks MATCH / 64x1120 ($(tail -1 "$lg" | cut -c1-140))"; return 1; fi
  [[ "$sha" == "$SHA21" ]] && pass "${tag}_results_sha_is_productions ($sha)" || { fail "${tag}_results_sha" "$sha, production's is $SHA21"; return 1; }
}
banner "GPU cells: N=21, 64 x 1120"
run_cell A21 "$CU_BIN" || summary_exit
run_cell F1 "${CU_BIN}_f1" || summary_exit
run_cell F2 "${CU_BIN}_f2" || summary_exit
run_cell F3 "${CU_BIN}_f3" || summary_exit
run_cell A21b "$CU_BIN" || summary_exit

banner "Readings"
R1="$(ratio "${KMS[F1]}" "${KMS[A21]}")"; R2="$(ratio "${KMS[F2]}" "${KMS[A21]}")"; R3="$(ratio "${KMS[F3]}" "${KMS[A21]}")"; RB="$(ratio "${KMS[A21b]}" "${KMS[A21]}")"
info "A21" "${KMS[A21]} ms = $(ratio "${KMS[A21]}" "$PROD21") x production's $PROD21; A21b / A21 = $RB (the width of this session)"
if band "$R1" 1.03 1.05; then pass "P1_F1_in_band ($R1, registered 1.03 .. 1.05: twice in the row)"; elif band "$R1" 1.02 1.07; then info "P1_outside_statement" "$R1 (registered 1.03 .. 1.05)"; else fail "P1_REFUTED_F1" "$R1 (refuted below 1.02 or above 1.07)"; fi
if band "$R2" 1.06 1.09; then pass "P2_F2_in_band ($R2, registered 1.06 .. 1.09: twice and the mask of pos)"; elif band "$R2" 1.04 1.11; then info "P2_outside_statement" "$R2 (registered 1.06 .. 1.09)"; else fail "P2_REFUTED_F2" "$R2 (refuted below 1.04 or above 1.11)"; fi
if band "$R3" 0.98 1.03; then pass "P3_F3_in_band ($R3, registered 0.98 .. 1.03: the rule)"; elif le "$R3" 0.98; then info "P3_better_than_stated" "$R3 (registered 0.98 .. 1.03)"; elif le "$R3" 1.05; then info "P3_outside_statement" "$R3 (registered 0.98 .. 1.03)"; else fail "P3_REFUTED_F3" "$R3 > 1.05"; fi
info "parts" "twice = $(awk -v a="$R1" 'BEGIN{printf "%+.4f", a-1}'), the mask of pos = $(awk -v a="$R1" -v b="$R2" 'BEGIN{printf "%+.4f", b-a}'), the rule (its block and the smaller tree) = $(awk -v b="$R2" -v c="$R3" 'BEGIN{printf "%+.4f", c-b}')"
[[ -n "${TR:-}" ]] && info "trip_weight[F3]" "time $R3 / trips $TR = $(ratio "$R3" "$TR") x the default's trip (the ruler: 1.158)"
BEST="$(awk -v a="$R1" -v b="$R2" -v c="$R3" 'BEGIN{printf "%.4f", c-(b-a)-0.013}')"
if le "$BEST" 0.97; then info "B_estimate" "$BEST <= 0.97: a build that keeps the rows by pos is worth writing (455)"; else info "B_estimate" "$BEST > 0.97: not worth writing as it stands"; fi
if le "$R3" 0.97; then info "F3" "$R3 <= 0.97 at N=21: a candidate as it is; N=22 / N=23 and the -g path are 455's"; fi
info "ADOPTION" "none here: 454 is a measurement. 452 stays the production"
summary_exit
