#!/usr/bin/env bash
# 456_validate.sh -- PRODUCTION SWITCH: QMRV_PB 1 is the default (455's variant p: the rows kept by their pos); -g 21 23 through
#   the .py, the form of 452. Then one side cell: 455's b (-DQMRV_FSC=3) at N=23, against the -g run's N=23.
#
#   ORDER: static -> nvcc default (S9: == 455's p binary) -> S10 (-DQMRV_PB=0 == 452's kernel) -> the b binary -> codon ->
#   Y2 (CPU: default == -DQMRV_PB=0 per record, first Y2_RECORDS records of N=21) -> RS (rowscan, N=21) -> T (CPU: on a slice of
#   each N of 21 .. 25 found here, the default has -DQMRV_PB=0's results per record and its scans / commits / frames to the unit)
#   -> G: ./456Py_kernel_maxd16_final -g 21 23 -> the verdict -> B23.
#
#   HARD: S9, S10, Y2, RS, T; at each N of the -g run the oracle, production's results.bin, the logic line (qmrv_pb=1 qmrv_fsc=0).
#   ADOPTION: all HARD, and kernel_ms <= 0.97 x 452's at each N of ADOPT_NS (set BEFORE the run and printed; default "21 22 23").
#   REGISTERED (against 452's 29,916.008 / 255,024.078 / 2,232,406.750 ms): G21 0.925 .. 0.950 x (455: 0.9348),
#       G22 0.925 .. 0.950 (455: 0.9359 x production's), G23 0.920 .. 0.950 (about 34 min 50 s).
#   SIDE CELL B23 (after the verdict; not part of the adoption; B23=0 leaves it out): 0.985 .. 1.005 x G23.
#       <= 0.99 -> the rule is worth a production cell at N=24 / 25; above -> it stays a switch.
#
# Run:  bash 456_validate.sh 2>&1 | tee 456_validate_stdout.log     (about 85 minutes: builds and CPU 8, -g 21 23 about 40, B23 35.
#       B23=0: about 50 minutes.  GPU=0 stops before the run.)
set -u
REV=456
CU_SRC="${REV}_kernel_maxd16.cu"; PY_SRC="${REV}Py_kernel_maxd16_final.py"; CU_BIN="${REV}_kernel_maxd16"; PY_BIN="${REV}Py_kernel_maxd16_final"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"; CUOBJDUMP="${CUOBJDUMP:-/usr/local/cuda/bin/cuobjdump}"; CODON="${CODON:-codon}"; ARCH="${ARCH:-sm_86}"
GPU="${GPU:-1}"; B23="${B23:-1}"; SASS_CHECK="${SASS_CHECK:-1}"; Y2="${Y2:-1}"; Y2_RECORDS="${Y2_RECORDS:-1000}"; CLK_INTERVAL="${CLK_INTERVAL:-2}"; CPU_TIMEOUT="${CPU_TIMEOUT:-40m}"
NMIN="${NMIN:-21}"; NMAX="${NMAX:-23}"; ADOPT="${ADOPT:-0.97}"; ADOPT_NS="${ADOPT_NS:-21 22 23}"
OLD_FLAGS="-DQMRV_PB=0"; ZERO_FLAGS="-DQMRV_PB=0 -DQMRV_CK2=0 -DQMRV_BITSH=0 -DQMRV_RPOS=0"; B_FLAGS="-DQMRV_FSC=3"
QMRV_SHA_P=f1c8210d933c0cbb; QMRV_REAL_P=638; PP_SHA_P=4986b76340ce5385
QMRV_SHA_B=3b6358fad516d7c9; QMRV_REAL_B=671
QMRV_SHA_452=0703d25f59090e28; QMRV_REAL_452=812; PP_SHA_452=480b4248e77204dc; PP_SHA_447=ef50c4f96e24415d
declare -A IN=([21]="constellations_N21_6.bin.soa_ref_361.bin.maxd14only_363.bin.sched394f.bin" [22]="constellations_N22_7.bin.soa_ref_361.bin.maxd14only_363.bin.sched394f.bin" [23]="constellations_N23_7.bin.soa_ref_361.bin.maxd16only_413.bin.sched394f.bin" [24]="constellations_N24_7.bin.soa_ref_361.bin.d16only_415.bin.sched394f.bin" [25]="constellations_N25_7.bin.soa_ref_361.bin.d17only_417.bin.sched394f.bin")
declare -A ORACLE=([21]=314666222712 [22]=2691008701644 [23]=24233937684440 [24]=227514171973736)
declare -A PROD=([21]=29916.008 [22]=255024.078 [23]=2232406.750 [24]=20325846)
declare -A BINSHA=([21]="${SHA21:-aaee8e89}" [22]="${SHA22:-756cffdf}" [23]="${SHA23:-b56eeda5}" [24]=ca1aecec)
declare -A REG_LO=([21]=0.925 [22]=0.925 [23]=0.920); declare -A REG_HI=([21]=0.950 [22]=0.950 [23]=0.950)
declare -A EVERY=([21]=4000 [22]=60000 [23]=150000 [24]=400000 [25]=1500000)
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

banner "456: static   (ADOPT_NS = $ADOPT_NS, set before the run)"
for f in "$CU_SRC" "$PY_SRC"; do [[ -s "$f" ]] && pass "file_present[$f]" || { fail "file_present[$f]" "missing"; summary_exit; }; done
declare -A INP
INP[21]="$(locate "${IN[21]}")"
[[ -n "${INP[21]}" ]] && pass "input_located[N=21] ${INP[21]}" || { fail "input_located[N=21]" "${IN[21]} not found"; summary_exit; }
grep -q '^REV_TAG:str="456"' "$PY_SRC" && pass "source_rev_tag_is_456" || fail "source_rev_tag_is_456" "REV_TAG is not 456"
grep -q 'CRunnerEntry(17,"./456_kernel_maxd16","NQ_BLOCK=64 NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 "' "$PY_SRC" && pass "source_table_entry_456_binary" || fail "source_table_entry_456_binary" "the maxd17 entry does not name ./456_kernel_maxd16"
grep -q '^## 456' "$PY_SRC" && pass "py_revision_note_present" || fail "py_revision_note_present" "no '## 456 ...' block in the docstring"
grep -q 'rev456' "$CU_SRC" && pass "cu_header_note_present" || fail "cu_header_note_present" "no rev456 note"
ppsha() { gcc -E -P -x c "$@" "$CU_SRC" 2>/dev/null | awk '/^static uint64_t process_queue_mrv\(/{f=1} f{print} f&&/^}/{exit}' | sha256sum | cut -c1-16; }
PP="$(ppsha)"; PO="$(ppsha $OLD_FLAGS)"; PZ="$(ppsha $ZERO_FLAGS)"
[[ "$PP" == "$PP_SHA_P" ]] && pass "cu_default_search_text_is_455s_p (sha $PP)" || { fail "cu_default_search_text_is_455s_p" "sha $PP, 455's p is $PP_SHA_P"; summary_exit; }
[[ "$PO" == "$PP_SHA_452" ]] && pass "cu_PB0_search_text_is_452s (sha $PO)" || { fail "cu_PB0_search_text_is_452s" "sha $PO, 452 is $PP_SHA_452"; summary_exit; }
[[ "$PZ" == "$PP_SHA_447" ]] && pass "cu_PB0_three_zeros_search_text_is_447s (sha $PZ)" || { fail "cu_PB0_three_zeros_search_text_is_447s" "sha $PZ, 447 is $PP_SHA_447"; summary_exit; }
grep -q '^#define QMRV_PB 1 ' "$CU_SRC" && grep -q '^#define QMRV_FSC 0 ' "$CU_SRC" && pass "cu_defaults_are_PB_1_FSC_0" || fail "cu_defaults_are_PB_1_FSC_0" "the default of QMRV_PB / QMRV_FSC"
[[ "$HARDFAIL" -gt 0 ]] && summary_exit
mkdir -p "$LOGDIR/sass" "$LOGDIR/bins"; pass "logdir_created[$LOGDIR]"
{ echo "=== $REV env (pre) $(date -Is) ==="; nvidia-smi 2>&1; "$NVCC" --version 2>&1; } > "$LOGDIR/00_env_pre.txt" 2>&1

banner "Building"
frame_of() { grep -A2 'Function properties for _Z15kernel_qmrv_gpu' "$1" | tr '\n' ' ' | grep -o '[0-9]* bytes stack frame, [0-9]* bytes spill stores.*Used [0-9]* registers' | sed 's/, [0-9]* bytes spill loads ptxas info *: /, /'; }
rm -f "$CU_BIN"; "$NVCC" -O3 -arch="$ARCH" -lineinfo -Xptxas -v -o "$CU_BIN" "$CU_SRC" -lcuda > "$LOGDIR/05_nvcc_${REV}.log" 2>&1
[[ -x "$CU_BIN" ]] && pass "nvcc_build[$CU_BIN]" || { fail "nvcc_build[$CU_BIN]" "$(grep -i error "$LOGDIR/05_nvcc_${REV}.log" | head -3)"; summary_exit; }
"$CUOBJDUMP" -sass "./$CU_BIN" > "$LOGDIR/sass/${CU_BIN}.txt" 2>&1
read -r D_SHA D_REAL <<< "$(sass_stat "$LOGDIR/sass/${CU_BIN}.txt" kernel_qmrv_gpu)"
FR="$(frame_of "$LOGDIR/05_nvcc_${REV}.log")"
if [[ "$SASS_CHECK" != "1" ]]; then info "S9" "not checked (SASS_CHECK=$SASS_CHECK): sha $D_SHA real $D_REAL; $FR"
elif [[ "$D_SHA" == "$QMRV_SHA_P" && "$D_REAL" == "$QMRV_REAL_P" ]]; then pass "S9_default_qmrv_sass_is_455s_p (sha $D_SHA, real $D_REAL; $FR)"
else fail "S9_default_qmrv_sass_differs_from_455s_p" "sha $D_SHA real $D_REAL, recorded $QMRV_SHA_P / $QMRV_REAL_P ($FR)"; summary_exit; fi
OB="${CU_BIN}_pb0"; rm -f "$OB"; "$NVCC" -O3 -arch="$ARCH" -lineinfo -Xptxas -v $OLD_FLAGS -o "$OB" "$CU_SRC" -lcuda > "$LOGDIR/05_nvcc_${REV}_pb0.log" 2>&1
[[ -x "$OB" ]] || { fail "S10_nvcc_build" "$(grep -i error "$LOGDIR/05_nvcc_${REV}_pb0.log" | head -3)"; summary_exit; }
"$CUOBJDUMP" -sass "./$OB" > "$LOGDIR/sass/${OB}.txt" 2>&1
read -r O_SHA O_REAL <<< "$(sass_stat "$LOGDIR/sass/${OB}.txt" kernel_qmrv_gpu)"; rm -f "$OB"
if [[ "$SASS_CHECK" != "1" ]]; then info "S10" "not checked"
elif [[ "$O_SHA" == "$QMRV_SHA_452" && "$O_REAL" == "$QMRV_REAL_452" ]]; then pass "S10_PB0_build_is_452s_kernel (sha $O_SHA, real $O_REAL)"
else fail "S10_PB0_build_differs_from_452" "sha $O_SHA real $O_REAL, recorded $QMRV_SHA_452 / $QMRV_REAL_452"; summary_exit; fi
BB="${CU_BIN}_b"; rm -f "$BB"
if [[ "$B23" == "1" ]]; then
  "$NVCC" -O3 -arch="$ARCH" -lineinfo -Xptxas -v $B_FLAGS -o "$BB" "$CU_SRC" -lcuda > "$LOGDIR/05_nvcc_${REV}_b.log" 2>&1
  if [[ -x "$BB" ]]; then "$CUOBJDUMP" -sass "./$BB" > "$LOGDIR/sass/${BB}.txt" 2>&1
    read -r B_SHA B_REAL <<< "$(sass_stat "$LOGDIR/sass/${BB}.txt" kernel_qmrv_gpu)"
    [[ "$B_SHA" == "$QMRV_SHA_B" && "$B_REAL" == "$QMRV_REAL_B" ]] && pass "B_build_is_455s_b (sha $B_SHA, real $B_REAL; $(frame_of "$LOGDIR/05_nvcc_${REV}_b.log"))" || info "B_build" "sha $B_SHA real $B_REAL: NOT 455's b ($QMRV_SHA_B / $QMRV_REAL_B)"
  else info "B_build" "failed: no B23 cell ($(grep -i error "$LOGDIR/05_nvcc_${REV}_b.log" | head -1 | cut -c1-140))"; B23=0; fi
fi
if [[ -s rev386_validation_helpers.py ]]; then rm -f "$PY_BIN"; "$CODON" build -release "$PY_SRC" > "$LOGDIR/06_codon_${REV}.log" 2>&1
  [[ -x "$PY_BIN" ]] && pass "CB_codon_build[$PY_BIN]" || { fail "CB_codon_build" "$(tail -2 "$LOGDIR/06_codon_${REV}.log")"; summary_exit; }
elif [[ "$GPU" == "1" ]]; then fail "CB_codon_build" "rev386_validation_helpers.py is not in this directory"; summary_exit
else info "CB_codon_build" "skipped (rev386_validation_helpers.py not here; GPU=0)"; fi

banner "Y2 / RS / T (CPU)"
if [[ "$Y2" == "1" ]]; then
  gcc -O2 -fopenmp -x c -o "$LOGDIR/bins/cpu_d" "$CU_SRC" -lm > "$LOGDIR/07_gcc.log" 2>&1; gcc -O2 -fopenmp -x c $OLD_FLAGS -o "$LOGDIR/bins/cpu_o" "$CU_SRC" -lm >> "$LOGDIR/07_gcc.log" 2>&1
  [[ -x "$LOGDIR/bins/cpu_d" && -x "$LOGDIR/bins/cpu_o" ]] || { fail "gcc_build" "$(grep -m2 error "$LOGDIR/07_gcc.log")"; summary_exit; }
  NQ_LOGIC=qmrv "$LOGDIR/bins/cpu_d" 21 "${INP[21]}" "$LOGDIR/bins/y_d.bin" "$Y2_RECORDS" > "$LOGDIR/y2_d.log" 2>&1
  NQ_LOGIC=qmrv "$LOGDIR/bins/cpu_o" 21 "${INP[21]}" "$LOGDIR/bins/y_o.bin" "$Y2_RECORDS" > "$LOGDIR/y2_o.log" 2>&1
  if [[ -s "$LOGDIR/bins/y_d.bin" ]] && cmp -s "$LOGDIR/bins/y_d.bin" "$LOGDIR/bins/y_o.bin" && grep -q 'qmrv_pb=1 qmrv_fsc=0' "$LOGDIR/y2_d.log" && grep -q 'qmrv_pb=0 qmrv_fsc=0' "$LOGDIR/y2_o.log"; then pass "Y2_cpu_default_equals_PB0_per_record (first $Y2_RECORDS records of N=21, total_sum=$(field "$LOGDIR/y2_d.log" total_sum); the logic lines say qmrv_pb=1 / qmrv_pb=0)"
  else fail "Y2_cpu_default_vs_PB0" "the per-record outputs differ, or the logic line lacks qmrv_pb ($(grep -m1 'QMRV-' "$LOGDIR/y2_d.log" | cut -c1-120)) ($LOGDIR/y2_*.log)"; summary_exit; fi
  NQ_LOGIC=rowscan "$LOGDIR/bins/cpu_d" 21 "${INP[21]}" /dev/null > "$LOGDIR/rowscan_N21.log" 2>&1
  grep -q 'table_ne_masks=0 verdict=OK' "$LOGDIR/rowscan_N21.log" && pass "RS_rowscan_N21 ($(grep -o 'records=[0-9]*' "$LOGDIR/rowscan_N21.log" | head -1), table_ne_masks=0)" || { fail "RS_rowscan_N21" "$(tail -1 "$LOGDIR/rowscan_N21.log" | cut -c1-160)"; summary_exit; }
  gcc -O2 -x c -DQMRV_STATS -o "$LOGDIR/bins/cpu_sd" "$CU_SRC" -lm >> "$LOGDIR/07_gcc.log" 2>&1; gcc -O2 -x c -DQMRV_STATS $OLD_FLAGS -o "$LOGDIR/bins/cpu_so" "$CU_SRC" -lm >> "$LOGDIR/07_gcc.log" 2>&1
  tree() { grep -o ' scans=[0-9]* dead=[0-9]*\| two=[0-9]* commit=[0-9]*\| pop=[0-9]* popf=[0-9]* push=[0-9]* place=[0-9]*' "$1" | tr -d '\n'; }
  for n in 21 22 23 24 25; do
    [[ -n "${INP[$n]:-}" ]] || INP[$n]="$(locate "${IN[$n]}")"; [[ -n "${INP[$n]}" ]] || { info "T[N=$n]" "input ${IN[$n]} not found: left out"; continue; }
    off=$(( ${EVERY[$n]} / 2 )); [[ "$n" == "21" ]] && off=0
    python3 - "${INP[$n]}" "$LOGDIR/bins/slice_N$n.bin" "${EVERY[$n]}" "$off" <<'PYEOF'
import sys, os
src, dst, k, off = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
n = os.path.getsize(src) // 28
with open(src, 'rb') as f, open(dst, 'wb') as g:
    for i in range(off, n, k):
        f.seek(28 * i); g.write(f.read(28))
PYEOF
    ( NQ_LOGIC=qmrv timeout "$CPU_TIMEOUT" "$LOGDIR/bins/cpu_so" "$n" "$LOGDIR/bins/slice_N$n.bin" "$LOGDIR/bins/s${n}_o.bin" > "$LOGDIR/cpu_N${n}_pb0.log" 2>&1 ) &
    ( NQ_LOGIC=qmrv timeout "$CPU_TIMEOUT" "$LOGDIR/bins/cpu_sd" "$n" "$LOGDIR/bins/slice_N$n.bin" "$LOGDIR/bins/s${n}_d.bin" > "$LOGDIR/cpu_N${n}_d.log" 2>&1 ) &
  done
  wait
  for n in 21 22 23 24 25; do
    [[ -n "${INP[$n]:-}" ]] || continue
    recs=$(( $(stat -c %s "$LOGDIR/bins/slice_N$n.bin" 2>/dev/null || echo 0) / 28 ))
    to="$(field "$LOGDIR/cpu_N${n}_pb0.log" trips)"; td="$(field "$LOGDIR/cpu_N${n}_d.log" trips)"
    if [[ -z "$to" || -z "$td" ]]; then
      if grep -q 'QMRV-\|OVERFLOW' "$LOGDIR/cpu_N${n}_d.log"; then fail "T[N=$n]_default_stopped" "$(grep -m1 'QMRV-\|OVERFLOW' "$LOGDIR/cpu_N${n}_d.log" | cut -c1-160)"
      elif [[ "$n" == "21" ]]; then fail "T[N=21]_no_reading" "not finished within $CPU_TIMEOUT"
      else info "T[N=$n]" "not finished within $CPU_TIMEOUT ($recs records): no reading"; fi
    elif cmp -s "$LOGDIR/bins/s${n}_o.bin" "$LOGDIR/bins/s${n}_d.bin" && [[ -n "$(tree "$LOGDIR/cpu_N${n}_d.log")" && "$(tree "$LOGDIR/cpu_N${n}_d.log")" == "$(tree "$LOGDIR/cpu_N${n}_pb0.log")" ]]; then
      pass "T[N=$n] default == PB0 per record, and 452's tree to the unit ($recs records, every ${EVERY[$n]}-th, total_sum=$(field "$LOGDIR/cpu_N${n}_d.log" total_sum); trips $(ratio "$td" "$to"))"
    else fail "T[N=$n]_default_vs_PB0" "the per-record outputs or the counters differ ($LOGDIR/cpu_N${n}_*.log)"; fi
  done
  [[ "$HARDFAIL" -gt 0 ]] && summary_exit
else info "Y2" "left out (Y2=0)"; fi
if [[ "$GPU" != "1" ]]; then info "GPU" "GPU=0: stopping before the run"; summary_exit; fi

apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr -d ' ')"; [[ -z "$apps" ]] || { fail "G_gpu_empty_before" "compute process(es) present: $apps"; summary_exit; }
banner "GPU: ./$PY_BIN -g $NMIN $NMAX"
printf 'cell\tN\tbinary\tkernel_ms\ttotal_sum\tresults_sha\tover\n' > "$TSV"
CL="${REV}_crunner_logs"; [[ -d "$CL" ]] && mv "$CL" "${CL}.before_${TS}"
echo "time,sm_mhz,mem_mhz,power_w,temp_c,util_pct" > "$LOGDIR/clk.tsv"
( while true; do nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader,nounits 2>/dev/null; sleep "$CLK_INTERVAL"; done ) >> "$LOGDIR/clk.tsv" 2>/dev/null &
CLK_PID=$!; G_START="$(date -Is)"; touch "$LOGDIR/.g_start"
"./$PY_BIN" -g "$NMIN" "$NMAX" > "$LOGDIR/g_stdout.log" 2>&1; G_RC=$?
kill "$CLK_PID" 2>/dev/null; wait "$CLK_PID" 2>/dev/null || true; CLK_PID=""
cp -r "$CL" "$LOGDIR/" 2>/dev/null || true
grep -E '^ *2[0-9]:' "$LOGDIR/g_stdout.log" | sed 's/^/      /'
[[ "$G_RC" == "0" ]] && pass "G_run_rc0 (started $G_START)" || fail "G_run_rc" "rc=$G_RC ($(tail -1 "$LOGDIR/g_stdout.log" | cut -c1-160))"
if grep -qE 'crunner-input-missing|crunner-unsupported|count-mismatch' "$CL/dispatch.log" 2>/dev/null; then fail "G_dispatch_log" "$(grep -E 'crunner-input-missing|crunner-unsupported|count-mismatch' "$CL/dispatch.log" | head -1 | cut -c1-200)"; fi
declare -A GMS=(); declare -A GR=()
for n in $(seq "$NMIN" "$NMAX"); do
  lg="$CL/crunner_${CU_BIN}_N${n}.log"; T="G${n}"
  [[ -s "$lg" ]] || { fail "$T" "no $lg"; continue; }
  kms="$(field "$lg" kernel_ms)"; tot="$(field "$lg" total_sum)"
  out="$(ls -t /tmp/crunner_N${n}_results_reordered.bin /tmp/crunner_N${n}_results.bin 2>/dev/null | head -1)"; sha="-"
  [[ -n "$out" && "$out" -nt "$LOGDIR/.g_start" ]] && sha="$(sha256sum "$out" | cut -c1-16)"
  R="$(ratio "${kms:-0}" "${PROD[$n]}")"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$T" "$n" "$CU_BIN" "${kms:-?}" "${tot:-?}" "$sha" "$R" >> "$TSV"
  if [[ -n "$kms" && "$tot" == "${ORACLE[$n]}" ]] && grep -q '\[gpu-run-correctness\] MATCH' "$lg" && grep -q '\[gpu-config\] BLOCK=64 MAX_BLOCKS=1120 ' "$lg" && grep -q '\[gpu-logic\].*logic=qmrv .*qmrv_poploop=2 .*qmrv_idem=1 qmrv_noundo=1 qmrv_twocf=1 .*qmrv_posb=1 qmrv_slk=0 qmrv_pb=1 qmrv_fsc=0' "$lg" && grep -q 'local_bytes_per_thread=96 ' "$lg"; then
    pass "$T [N=$n, qmrv, 64x1120, pb=1, 96 B] kernel_ms=$kms ($(hms "$kms")) total_sum=$tot MATCH = $R x 452's ${PROD[$n]}"; GMS[$n]="$kms"; GR[$n]="$R"
  else fail "$T" "total_sum=${tot:-?} (oracle ${ORACLE[$n]}), kernel_ms=${kms:-?}, or the log lacks MATCH / 64x1120 / qmrv_pb=1 qmrv_fsc=0 / 96 B ($lg)"; continue; fi
  [[ "${sha:0:8}" == "${BINSHA[$n]}" ]] && pass "${T}_results_sha_is_productions (${sha:0:8})" || fail "${T}_results_sha" "${sha} ($out), production's is ${BINSHA[$n]}"
  if [[ -n "${REG_LO[$n]:-}" ]]; then if band "$R" "${REG_LO[$n]}" "${REG_HI[$n]}"; then pass "P_${T}_in_band ($R, registered ${REG_LO[$n]} .. ${REG_HI[$n]})"; else info "P_${T}_outside_statement" "$R (registered ${REG_LO[$n]} .. ${REG_HI[$n]})"; fi; fi
  if le 1.000 "$R" && [[ "$R" != "1.0000" ]]; then fail "${T}_slower_than_452" "$R x 452"; fi
done

banner "Verdict   (ADOPT_NS = $ADOPT_NS)"
MET=1
for n in $ADOPT_NS; do
  if [[ -n "${GR[$n]:-}" ]] && le "${GR[$n]}" "$ADOPT"; then info "ADOPT[N=$n]" "${GR[$n]} <= $ADOPT"; else info "ADOPT[N=$n]" "${GR[$n]:-no run} : NOT <= $ADOPT"; MET=0; fi
done
[[ "${#GMS[@]}" -eq "$(( NMAX - NMIN + 1 ))" ]] || MET=0
if [[ "$HARDFAIL" -eq 0 && "$MET" == "1" ]]; then info "ADOPTION_RULE_MET" "456 is production for N=$NMIN .. $NMAX: $(for n in $(seq "$NMIN" "$NMAX"); do printf 'N=%s %s ms (%s)  ' "$n" "${GMS[$n]}" "$(hms "${GMS[$n]}")"; done)"
else info "ADOPTION_RULE_NOT_MET" "production stays 452"; fi

if [[ "$B23" != "1" ]]; then info "B23" "left out"; summary_exit; fi
[[ -n "${GMS[23]:-}" ]] || { info "B23" "no G23 to compare with: left out"; summary_exit; }
[[ -n "${INP[23]:-}" ]] || INP[23]="$(locate "${IN[23]}")"; [[ -n "${INP[23]}" ]] || { info "B23" "input ${IN[23]} not found: left out"; summary_exit; }
banner "Side cell: B23 = ./$BB (-DQMRV_FSC=3) at N=23, 64 x 1120   (the verdict above stands whatever this gives)"
apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr -d ' ')"; [[ -z "$apps" ]] || { info "B23" "compute process(es) present ($apps): left out"; summary_exit; }
echo "time,sm_mhz,mem_mhz,power_w,temp_c,util_pct" > "$LOGDIR/clk_B23.tsv"
( while true; do nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader,nounits 2>/dev/null; sleep "$CLK_INTERVAL"; done ) >> "$LOGDIR/clk_B23.tsv" 2>/dev/null &
CLK_PID=$!
env -u NQ_PAD_MB -u NQ_CARVEOUT -u NQ_EXTRA_CTX -u NQ_LAYOUT -u NQ_REC_OUT NQ_BLOCK=64 NQ_MAX_BLOCKS=1120 NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 \
  timeout --signal=TERM --kill-after=60s 90m "./$BB" 23 "${INP[23]}" "$LOGDIR/bins/B23_results.bin" "${ORACLE[23]}" > "$LOGDIR/cell_B23.log" 2>&1; B_RC=$?
kill "$CLK_PID" 2>/dev/null; wait "$CLK_PID" 2>/dev/null || true; CLK_PID=""
bk="$(field "$LOGDIR/cell_B23.log" kernel_ms)"; bt="$(field "$LOGDIR/cell_B23.log" total_sum)"; bs="-"
[[ -s "$LOGDIR/bins/B23_results.bin" ]] && bs="$(sha256sum "$LOGDIR/bins/B23_results.bin" | cut -c1-8)"; rm -f "$LOGDIR/bins/B23_results.bin"
RB="$(ratio "${bk:-0}" "${GMS[23]}")"
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "B23" "23" "$BB" "${bk:-?}" "${bt:-?}" "$bs" "$RB" >> "$TSV"
if [[ "$B_RC" == "0" && -n "$bk" && "$bt" == "${ORACLE[23]}" && "$bs" == "${BINSHA[23]}" ]] && grep -q '\[gpu-run-correctness\] MATCH' "$LOGDIR/cell_B23.log" && grep -q '\[gpu-config\] BLOCK=64 MAX_BLOCKS=1120 ' "$LOGDIR/cell_B23.log" && grep -q 'qmrv_pb=1 qmrv_fsc=3' "$LOGDIR/cell_B23.log"; then
  pass "B23 [$BB, N=23, 64x1120, pb=1 fsc=3] kernel_ms=$bk ($(hms "$bk")) total_sum=$bt MATCH, results sha $bs = $RB x G23 ($(ratio "$bk" "${PROD[23]}") x 452's)"
  if band "$RB" 0.985 1.005; then pass "P_B23_in_band ($RB, registered 0.985 .. 1.005)"; else info "P_B23_outside_statement" "$RB (registered 0.985 .. 1.005)"; fi
  if le "$RB" 0.99; then info "B23_reading" "$RB <= 0.99: the rule is worth a production cell at N=24 / 25"; else info "B23_reading" "$RB > 0.99: the rule stays a switch (b / p: 1.0091 at N=21, 0.9998 at N=22)"; fi
else fail "B23" "rc=$B_RC total_sum=${bt:-?} (oracle ${ORACLE[23]}), results sha $bs (production's ${BINSHA[23]}), kernel_ms=${bk:-?}, or the log lacks MATCH / 64x1120 / qmrv_pb=1 qmrv_fsc=3"; fi
summary_exit
