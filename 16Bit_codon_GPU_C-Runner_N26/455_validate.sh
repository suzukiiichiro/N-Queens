#!/usr/bin/env bash
# 455_validate.sh -- TRIAL: the search with the rows kept by their pos (QMRV_PB), and 454's rule on it. The default build is 452's
#   kernel (production). Adoption is 456's (a production switch through -g 21 23); this revision screens and measures.
#
#   Four kernels from 455_kernel_maxd16.cu:
#     (default)                       452's kernel: search text sha 480b4248e77204dc, SASS sha 0703d25f, 812                  HARD
#     p   -DQMRV_PB=1                 the rows by pos; 452's tree node for node (CPU: scans / commits / frames identical).
#     pt  -DQMRV_PB=1 -DQMRV_FSC=1    p, and twice in the row evaluation (the price of that instruction on this build).
#     b   -DQMRV_PB=1 -DQMRV_FSC=3    p, twice and 454's rule: the build 454 estimated (0.9688 at N=21, 0.9629 at N=22).
#   ORDER: static -> nvcc default (S9) -> the three variants (SASS, frame, static weight) -> CPU: per-record results of p / pt / b
#   == the default's on the first Y2_RECORDS records of N=21 (HARD); on every 4000th record p walks the default's tree (HARD) and
#   b's trips against the default's; b == default per record on a slice of N=22 .. 25 where the input is found (HARD)
#   -> GPU, N=21, 64 x 1120: A21, P, PT, B, A21b -> GPU, N=22: A22, then B22 if B <= SCREEN_B x A21, P22 if P <= SCREEN_P x A21.
#   HARD at every cell: the oracle, MATCH, 64 x 1120, the results.bin sha == production's (N=21 aaee8e89, N=22 756cffdf).
#
#   PRE-REGISTERED (N=21 against A21 of this run; N=22 against A22 of this run):
#     P1  P  is 0.965 .. 0.995 x (a frame is two extractions, not four; the push one field less; no table read in the two-row
#            count or when a frame's row is evaluated again).                       Refuted: > 1.01.
#     P2  PT is P + 0.035 .. 0.055 (454: twice was + 0.0487 at N=21, + 0.0443 at N=22). Refuted: > P + 0.07.
#     P3  B  is 0.945 .. 0.985 x at N=21 (454's estimate 0.9688).                   Refuted: > 1.00.
#     P4  B  is 0.940 .. 0.980 x at N=22 (454's estimate 0.9629).                   Refuted: > 0.99.
#   ADOPTION LINE (456): B22 (or P22) <= 0.97 x A22 with the oracle, MATCH and production's results.bin -> 456 makes that build the
#     default and runs -g 21 23. Above the line: 452 stays, and what was measured here is recorded.
#
# Run:  bash 455_validate.sh 2>&1 | tee 455_validate_stdout.log
#       (about 25 minutes: builds and CPU 6, N=21 cells 3, N=22 cells 9 .. 13.  GPU=0 stops before the cells; N22=0 leaves N=22 out;
#        BIGN=0 leaves the CPU slices of N=22 .. 25 out)
set -u
REV=455
CU_SRC="${REV}_kernel_maxd16.cu"; PY_SRC="${REV}Py_kernel_maxd16_final.py"; CU_BIN="${REV}_kernel_maxd16"; PY_BIN="${REV}Py_kernel_maxd16_final"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"; CUOBJDUMP="${CUOBJDUMP:-/usr/local/cuda/bin/cuobjdump}"; CODON="${CODON:-codon}"; ARCH="${ARCH:-sm_86}"
GPU="${GPU:-1}"; N22="${N22:-1}"; BIGN="${BIGN:-1}"; SASS_CHECK="${SASS_CHECK:-1}"; Y2="${Y2:-1}"; Y2_RECORDS="${Y2_RECORDS:-1000}"; STATS_EVERY="${STATS_EVERY:-4000}"
SCREEN_B="${SCREEN_B:-0.99}"; SCREEN_P="${SCREEN_P:-0.985}"; ADOPT_LINE=0.97; CPU_TIMEOUT="${CPU_TIMEOUT:-40m}"
ZERO_FLAGS="-DQMRV_CK2=0 -DQMRV_BITSH=0 -DQMRV_RPOS=0"
declare -A VFLAGS=([p]="-DQMRV_PB=1" [pt]="-DQMRV_PB=1 -DQMRV_FSC=1" [b]="-DQMRV_PB=1 -DQMRV_FSC=3")
declare -A IN=([21]="constellations_N21_6.bin.soa_ref_361.bin.maxd14only_363.bin.sched394f.bin" [22]="constellations_N22_7.bin.soa_ref_361.bin.maxd14only_363.bin.sched394f.bin" [23]="constellations_N23_7.bin.soa_ref_361.bin.maxd16only_413.bin.sched394f.bin" [24]="constellations_N24_7.bin.soa_ref_361.bin.d16only_415.bin.sched394f.bin" [25]="constellations_N25_7.bin.soa_ref_361.bin.d17only_417.bin.sched394f.bin")
declare -A ORACLE=([21]=314666222712 [22]=2691008701644)
declare -A BINSHA=([21]="${SHA21:-aaee8e89}" [22]="${SHA22:-756cffdf}")
declare -A PROD=([21]=29916.008 [22]=255024.078)
declare -A EVERY=([22]=60000 [23]=150000 [24]=400000 [25]=1500000)
declare -A CELL_TIMEOUT=([21]=10m [22]=25m)
QMRV_SHA_447=7738e911e7606793; QMRV_REAL_447=806; PP_SHA_447=ef50c4f96e24415d
QMRV_SHA_TB=0703d25f59090e28; QMRV_REAL_TB=812; PP_SHA_TB=480b4248e77204dc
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

banner "455: static"
for f in "$CU_SRC" "$PY_SRC"; do [[ -s "$f" ]] && pass "file_present[$f]" || { fail "file_present[$f]" "missing"; summary_exit; }; done
declare -A INP
INP[21]="$(locate "${IN[21]}")"
[[ -n "${INP[21]}" ]] && pass "input_located[N=21] ${INP[21]}" || { fail "input_located[N=21]" "${IN[21]} not found"; summary_exit; }
grep -q '^REV_TAG:str="455"' "$PY_SRC" && pass "source_rev_tag_is_455" || fail "source_rev_tag_is_455" "REV_TAG is not 455"
grep -q 'CRunnerEntry(17,"./455_kernel_maxd16","NQ_BLOCK=64 NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 "' "$PY_SRC" && pass "source_table_entry_455_binary" || fail "source_table_entry_455_binary" "the maxd17 entry does not name ./455_kernel_maxd16"
grep -q '^## 455' "$PY_SRC" && pass "py_revision_note_present" || fail "py_revision_note_present" "no '## 455 ...' block in the docstring"
grep -q 'rev455' "$CU_SRC" && pass "cu_header_note_present" || fail "cu_header_note_present" "no rev455 note"
ppsha() { gcc -E -P -x c "$@" "$CU_SRC" 2>/dev/null | awk '/^static uint64_t process_queue_mrv\(/{f=1} f{print} f&&/^}/{exit}' | sha256sum | cut -c1-16; }
PP="$(ppsha)"; PZ="$(ppsha $ZERO_FLAGS)"
[[ "$PP" == "$PP_SHA_TB" ]] && pass "cu_default_search_text_is_452s (sha $PP)" || { fail "cu_default_search_text_is_452s" "sha $PP, 452 is $PP_SHA_TB"; summary_exit; }
[[ "$PZ" == "$PP_SHA_447" ]] && pass "cu_three_zeros_search_text_is_447s (sha $PZ)" || { fail "cu_three_zeros_search_text_is_447s" "sha $PZ"; summary_exit; }
grep -q '^#define QMRV_PB 0 ' "$CU_SRC" && grep -q '^#define QMRV_FSC 0 ' "$CU_SRC" && pass "cu_defaults_are_PB_0_FSC_0" || fail "cu_defaults_are_PB_0_FSC_0" "the default of QMRV_PB / QMRV_FSC"
PPT="$(ppsha ${VFLAGS[p]})"; PTT="$(ppsha ${VFLAGS[pt]})"; PBT="$(ppsha ${VFLAGS[b]})"
[[ "$PPT" != "$PP" && "$PTT" != "$PPT" && "$PBT" != "$PTT" && "$PBT" != "$PPT" ]] && pass "cu_variants_change_the_search_text (p $PPT, pt $PTT, b $PBT)" || fail "cu_variants_text" "p $PPT pt $PTT b $PBT default $PP"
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
for v in p pt b; do
  VB="${CU_BIN}_$v"; rm -f "$VB"; "$NVCC" -O3 -arch="$ARCH" -lineinfo -Xptxas -v ${VFLAGS[$v]} -o "$VB" "$CU_SRC" -lcuda > "$LOGDIR/05_nvcc_${REV}_$v.log" 2>&1
  [[ -x "$VB" ]] || { fail "V_build[$VB]" "$(grep -i error "$LOGDIR/05_nvcc_${REV}_$v.log" | head -2)"; summary_exit; }
  "$CUOBJDUMP" -sass "./$VB" > "$LOGDIR/sass/${VB}.txt" 2>&1
  read -r V_SHA V_REAL <<< "$(sass_stat "$LOGDIR/sass/${VB}.txt" kernel_qmrv_gpu)"
  V_OPS="$(sass_ops "$LOGDIR/sass/${VB}.txt" kernel_qmrv_gpu)"
  FR="$(grep -A2 'Function properties for _Z15kernel_qmrv_gpu' "$LOGDIR/05_nvcc_${REV}_$v.log" | tr '\n' ' ' | grep -o '[0-9]* bytes stack frame, [0-9]* bytes spill stores.*Used [0-9]* registers' | sed 's/, [0-9]* bytes spill loads ptxas info *: /, /')"
  BREV="$(awk '/Function : .*kernel_qmrv_gpu/{f=1;next} /Function : /{f=0} f' "$LOGDIR/sass/${VB}.txt" | grep -c 'BREV')"
  if [[ "$V_SHA" == "$D_SHA" ]]; then fail "V_build[$v]_is_the_default_kernel" "sha $V_SHA: the variant's flags did not reach the kernel"
  else pass "V_build[$v] ${VFLAGS[$v]}: sha $V_SHA, real $V_REAL (default $D_REAL); $FR; BREV x $BREV"; fi
  info "V_static[$v]" "against the default: $(ops_delta "$D_OPS" "$V_OPS")"
  if echo "$FR" | grep -q ', 0 bytes spill'; then FB="$(echo "$FR" | grep -o '^[0-9]*')"; [[ "${FB:-999}" -le 112 ]] && pass "V_frame[$v]_${FB}B_no_spill (452: 112 B)" || info "V_frame[$v]" "LARGER than 452's 112 B: $FR"
  else info "V_frame[$v]" "not read, or spill: $FR"; fi
done

banner "CPU: per-record results, the tree, trips"
TRB=""; TRP=""; BIGFAIL=0
if [[ "$Y2" == "1" ]]; then
  : > "$LOGDIR/07_gcc.log"
  for v in d p pt b; do fl=""; [[ "$v" != "d" ]] && fl="${VFLAGS[$v]}"
    gcc -O2 -fopenmp -x c $fl -o "$LOGDIR/bins/cpu_$v" "$CU_SRC" -lm >> "$LOGDIR/07_gcc.log" 2>&1
    [[ -x "$LOGDIR/bins/cpu_$v" ]] || { fail "gcc_build[$v]" "$(grep -m2 error "$LOGDIR/07_gcc.log")"; summary_exit; }
    NQ_LOGIC=qmrv "$LOGDIR/bins/cpu_$v" 21 "${INP[21]}" "$LOGDIR/bins/y_$v.bin" "$Y2_RECORDS" > "$LOGDIR/y2_$v.log" 2>&1
  done
  for v in p pt b; do
    if [[ -s "$LOGDIR/bins/y_d.bin" ]] && cmp -s "$LOGDIR/bins/y_d.bin" "$LOGDIR/bins/y_$v.bin"; then pass "Y2_cpu_${v}_equals_default_per_record (first $Y2_RECORDS records of N=21, total_sum=$(field "$LOGDIR/y2_$v.log" total_sum))"
    else fail "Y2_cpu_${v}_vs_default" "the per-record outputs differ ($(grep -m1 'QMRV-' "$LOGDIR/y2_$v.log" | cut -c1-120)) ($LOGDIR/y2_*.log)"; summary_exit; fi
  done
  SLS="$LOGDIR/bins/slice_N21_every${STATS_EVERY}.bin"
  python3 - "${INP[21]}" "$SLS" "$STATS_EVERY" 0 <<'PYEOF'
import sys, os
src, dst, k, off = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
n = os.path.getsize(src) // 28
with open(src, 'rb') as f, open(dst, 'wb') as g:
    for i in range(off, n, k):
        f.seek(28 * i); g.write(f.read(28))
PYEOF
  for v in d p b; do fl=""; [[ "$v" != "d" ]] && fl="${VFLAGS[$v]}"
    gcc -O2 -x c -DQMRV_STATS $fl -o "$LOGDIR/bins/cpu_s$v" "$CU_SRC" -lm >> "$LOGDIR/07_gcc.log" 2>&1
    ( NQ_LOGIC=qmrv "$LOGDIR/bins/cpu_s$v" 21 "$SLS" "$LOGDIR/bins/s_$v.bin" > "$LOGDIR/stats_$v.log" 2>&1 ) &
  done
  wait
  T_D="$(field "$LOGDIR/stats_d.log" trips)"; T_P="$(field "$LOGDIR/stats_p.log" trips)"; T_B="$(field "$LOGDIR/stats_b.log" trips)"
  tree() { grep -o ' scans=[0-9]* dead=[0-9]*\| two=[0-9]* commit=[0-9]*\| pop=[0-9]* popf=[0-9]* push=[0-9]* place=[0-9]*' "$1" | tr -d '\n'; }
  if [[ -n "$T_D" && -n "$T_P" ]] && cmp -s "$LOGDIR/bins/s_d.bin" "$LOGDIR/bins/s_p.bin" && [[ -n "$(tree "$LOGDIR/stats_d.log")" && "$(tree "$LOGDIR/stats_d.log")" == "$(tree "$LOGDIR/stats_p.log")" ]]; then
    TRP="$(ratio "$T_P" "$T_D")"; pass "ST_cpu_p_walks_the_defaults_tree (every ${STATS_EVERY}-th record of N=21: scans, dead, two-row nodes, commits, pops, frames, queens identical; trips $T_P / $T_D = $TRP)"
  else fail "ST_cpu_p_tree" "p's counters or per-record outputs differ from the default's ($LOGDIR/stats_d.log, stats_p.log)"; summary_exit; fi
  if [[ -n "$T_B" ]] && cmp -s "$LOGDIR/bins/s_d.bin" "$LOGDIR/bins/s_b.bin"; then TRB="$(ratio "$T_B" "$T_D")"; pass "ST_cpu_b_equals_default_per_record (every ${STATS_EVERY}-th record of N=21); trips $T_B / $T_D = $TRB (454's f3: 0.8706), scans $(ratio "$(field "$LOGDIR/stats_b.log" scans)" "$(field "$LOGDIR/stats_d.log" scans)")"
  else fail "ST_cpu_b_on_the_slice" "trips ${T_B:-?} / ${T_D:-?}, or the per-record outputs differ ($LOGDIR/stats_*.log)"; summary_exit; fi
  if [[ "$BIGN" == "1" ]]; then
    for n in 22 23 24 25; do
      INP[$n]="$(locate "${IN[$n]}")"; [[ -n "${INP[$n]}" ]] || { info "CPU[N=$n]" "input ${IN[$n]} not found: left out"; continue; }
      python3 - "${INP[$n]}" "$LOGDIR/bins/slice_N$n.bin" "${EVERY[$n]}" "$(( ${EVERY[$n]} / 2 ))" <<'PYEOF'
import sys, os
src, dst, k, off = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
n = os.path.getsize(src) // 28
with open(src, 'rb') as f, open(dst, 'wb') as g:
    for i in range(off, n, k):
        f.seek(28 * i); g.write(f.read(28))
PYEOF
      ( NQ_LOGIC=qmrv timeout "$CPU_TIMEOUT" "$LOGDIR/bins/cpu_sd" "$n" "$LOGDIR/bins/slice_N$n.bin" "$LOGDIR/bins/s${n}_d.bin" > "$LOGDIR/cpu_N${n}_d.log" 2>&1 ) &
      ( NQ_LOGIC=qmrv timeout "$CPU_TIMEOUT" "$LOGDIR/bins/cpu_sb" "$n" "$LOGDIR/bins/slice_N$n.bin" "$LOGDIR/bins/s${n}_b.bin" > "$LOGDIR/cpu_N${n}_b.log" 2>&1 ) &
    done
    wait
    for n in 22 23 24 25; do
      [[ -n "${INP[$n]:-}" ]] || continue
      recs=$(( $(stat -c %s "$LOGDIR/bins/slice_N$n.bin" 2>/dev/null || echo 0) / 28 ))
      td="$(field "$LOGDIR/cpu_N${n}_d.log" trips)"; tb="$(field "$LOGDIR/cpu_N${n}_b.log" trips)"
      if [[ -z "$td" || -z "$tb" ]]; then
        if grep -q 'QMRV-\|OVERFLOW' "$LOGDIR/cpu_N${n}_b.log"; then BIGFAIL=1; fail "CPU[N=$n]_b_stopped" "$(grep -m1 'QMRV-\|OVERFLOW' "$LOGDIR/cpu_N${n}_b.log" | cut -c1-160)"
        else info "CPU[N=$n]" "not finished within $CPU_TIMEOUT ($recs records): no reading"; fi
      elif cmp -s "$LOGDIR/bins/s${n}_d.bin" "$LOGDIR/bins/s${n}_b.bin"; then pass "CPU[N=$n] b == default per record ($recs records, every ${EVERY[$n]}-th, total_sum=$(field "$LOGDIR/cpu_N${n}_b.log" total_sum)); trips $(ratio "$tb" "$td")"
      else BIGFAIL=1; fail "CPU[N=$n]_b_vs_default" "the per-record outputs differ ($LOGDIR/cpu_N${n}_*.log)"; fi
    done
    [[ "$BIGFAIL" == "1" ]] && { echo "a CPU check of N=22 .. 25 failed: the GPU cells are not run"; summary_exit; }
  else info "BIGN" "left out (BIGN=0)"; fi
else info "Y2" "left out (Y2=0)"; fi
if [[ "$GPU" != "1" ]]; then info "GPU" "GPU=0: stopping before the cells"; summary_exit; fi

printf 'cell\tbinary\tN\tkernel_ms\ttotal_sum\tresults_sha\tpower_w\tsm_mhz\tover_A\n' > "$TSV"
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
run_cell() { # TAG BINARY N BASETAG
  local tag="$1" bin="$2" n="$3" base="$4" lg="$LOGDIR/cell_$1.log" out="$LOGDIR/bins/$1_results.bin"
  gpu_empty "$tag" || return 1
  echo "time,sm_mhz,mem_mhz,power_w,temp_c,util_pct" > "$LOGDIR/clk_${tag}.tsv"
  ( while true; do nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader,nounits 2>/dev/null; sleep 1; done ) >> "$LOGDIR/clk_${tag}.tsv" 2>/dev/null &
  local clkpid=$!
  env -u NQ_PAD_MB -u NQ_CARVEOUT -u NQ_EXTRA_CTX -u NQ_LAYOUT -u NQ_REC_OUT NQ_BLOCK=64 NQ_MAX_BLOCKS=1120 NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 \
    timeout --signal=TERM --kill-after=60s "${CELL_TIMEOUT[$n]}" "./$bin" "$n" "${INP[$n]}" "$out" "${ORACLE[$n]}" > "$lg" 2>&1; local rc=$?
  kill "$clkpid" 2>/dev/null; wait "$clkpid" 2>/dev/null || true
  local kms tot pw mhz sha="-"; kms="$(field "$lg" kernel_ms)"; tot="$(field "$lg" total_sum)"
  [[ -s "$out" ]] && sha="$(sha256sum "$out" | cut -c1-8)"; rm -f "$out"
  read -r pw mhz <<< "$(power_of "$LOGDIR/clk_${tag}.tsv")"
  local r="-"; [[ "$tag" != "$base" && -n "${KMS[$base]:-}" && -n "$kms" ]] && r="$(ratio "$kms" "${KMS[$base]}")"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$tag" "$bin" "$n" "${kms:-?}" "${tot:-?}" "$sha" "$pw" "$mhz" "$r" >> "$TSV"
  if [[ "$rc" == "0" && -n "$kms" && "$tot" == "${ORACLE[$n]}" ]] && grep -q '\[gpu-run-correctness\] MATCH' "$lg" && grep -q '\[gpu-config\] BLOCK=64 MAX_BLOCKS=1120 ' "$lg" && grep -q '\[gpu-logic\].*logic=qmrv ' "$lg"; then
    KMS[$tag]="$kms"; pass "$tag [$bin, N=$n, 64x1120] kernel_ms=$kms total_sum=$tot MATCH | ${pw} W, SM ${mhz} MHz$([[ "$r" != "-" ]] && echo " | $r x $base")"
  else fail "$tag" "rc=$rc total_sum=${tot:-?} (oracle ${ORACLE[$n]}), kernel_ms=${kms:-?}, or the log lacks MATCH / 64x1120 ($(tail -1 "$lg" | cut -c1-140))"; return 1; fi
  [[ "$sha" == "${BINSHA[$n]}" ]] && pass "${tag}_results_sha_is_productions ($sha)" || { fail "${tag}_results_sha" "$sha, production's is ${BINSHA[$n]}"; return 1; }
}
banner "GPU cells: N=21, 64 x 1120"
run_cell A21 "$CU_BIN" 21 A21 || summary_exit
run_cell P "${CU_BIN}_p" 21 A21 || summary_exit
run_cell PT "${CU_BIN}_pt" 21 A21 || summary_exit
run_cell B "${CU_BIN}_b" 21 A21 || summary_exit
run_cell A21b "$CU_BIN" 21 A21 || summary_exit

banner "Readings, N=21"
RP="$(ratio "${KMS[P]}" "${KMS[A21]}")"; RT="$(ratio "${KMS[PT]}" "${KMS[A21]}")"; RBB="$(ratio "${KMS[B]}" "${KMS[A21]}")"; RA="$(ratio "${KMS[A21b]}" "${KMS[A21]}")"
MEAN21="$(awk -v a="${KMS[A21]}" -v b="${KMS[A21b]}" 'BEGIN{printf "%.3f", (a+b)/2}')"
info "A21" "${KMS[A21]} ms = $(ratio "${KMS[A21]}" "${PROD[21]}") x production's ${PROD[21]}; A21b / A21 = $RA (the width of this session); against the mean of the two: P $(ratio "${KMS[P]}" "$MEAN21"), B $(ratio "${KMS[B]}" "$MEAN21")"
if band "$RP" 0.965 0.995; then pass "P1_P_in_band ($RP, registered 0.965 .. 0.995: the rows by pos, 452's tree)"; elif le "$RP" 0.965; then info "P1_better_than_stated" "$RP (registered 0.965 .. 0.995)"; elif le "$RP" 1.01; then info "P1_outside_statement" "$RP (registered 0.965 .. 0.995)"; else fail "P1_REFUTED_P" "$RP > 1.01"; fi
DT="$(awk -v a="$RP" -v b="$RT" 'BEGIN{printf "%.4f", b-a}')"
if band "$DT" 0.035 0.055; then pass "P2_twice_in_band (PT - P = $DT, registered 0.035 .. 0.055; 454: 0.0487)"; elif le "$DT" 0.07; then info "P2_outside_statement" "PT - P = $DT (registered 0.035 .. 0.055)"; else fail "P2_REFUTED_PT" "PT - P = $DT > 0.07"; fi
if band "$RBB" 0.945 0.985; then pass "P3_B_in_band ($RBB, registered 0.945 .. 0.985; 454's estimate 0.9688)"; elif le "$RBB" 0.945; then info "P3_better_than_stated" "$RBB (registered 0.945 .. 0.985)"; elif le "$RBB" 1.00; then info "P3_outside_statement" "$RBB (registered 0.945 .. 0.985)"; else fail "P3_REFUTED_B" "$RBB > 1.00"; fi
info "parts" "the rows by pos = $(awk -v a="$RP" 'BEGIN{printf "%+.4f", a-1}'), twice = $(awk -v a="$DT" 'BEGIN{printf "%+.4f", a}'), the rule (its block and the smaller tree) = $(awk -v b="$RT" -v c="$RBB" 'BEGIN{printf "%+.4f", c-b}')"
[[ -n "$TRB" ]] && info "trip_weight[B]" "time $RBB / trips $TRB = $(ratio "$RBB" "$TRB") x the default's trip (454's f3: 1.1705)"
if [[ "$N22" != "1" ]]; then info "N=22" "left out (N22=0)"; info "ADOPTION" "none here: no N=22 cell. 452 stays the production"; summary_exit; fi
CAND=""; le "$RBB" "$SCREEN_B" && CAND="b"; le "$RP" "$SCREEN_P" && CAND="$CAND p"
if [[ -z "${CAND// /}" ]]; then info "SCREEN" "B $RBB > $SCREEN_B and P $RP > $SCREEN_P at N=21: no N=22 cell"; info "ADOPTION" "none: 452 stays the production"; summary_exit; fi
INP[22]="$(locate "${IN[22]}")"; [[ -n "${INP[22]}" ]] || { info "N=22" "input ${IN[22]} not found: no N=22 cell"; info "ADOPTION" "none here: no N=22 cell. 452 stays the production"; summary_exit; }

banner "GPU cells: N=22, 64 x 1120 (candidates:$( for c in $CAND; do printf ' %s' "$c"; done ))"
run_cell A22 "$CU_BIN" 22 A22 || summary_exit
ADOPT=""
for c in $CAND; do
  TAG="$(echo "$c" | tr a-z A-Z)22"
  run_cell "$TAG" "${CU_BIN}_$c" 22 A22 || summary_exit
  R="$(ratio "${KMS[$TAG]}" "${KMS[A22]}")"
  if [[ "$c" == "b" ]]; then
    if band "$R" 0.940 0.980; then pass "P4_B22_in_band ($R, registered 0.940 .. 0.980; 454's estimate 0.9629)"; elif le "$R" 0.940; then info "P4_better_than_stated" "$R (registered 0.940 .. 0.980)"; elif le "$R" 0.99; then info "P4_outside_statement" "$R (registered 0.940 .. 0.980)"; else fail "P4_REFUTED_B22" "$R > 0.99"; fi
  fi
  if le "$R" "$ADOPT_LINE"; then ADOPT="$ADOPT $c($R)"; info "LINE[$c]" "$R <= $ADOPT_LINE x A22 (${KMS[$TAG]} ms; $(ratio "${KMS[$TAG]}" "${PROD[22]}") x production's ${PROD[22]})"
  else info "LINE[$c]" "$R > $ADOPT_LINE x A22 (${KMS[$TAG]} ms; $(ratio "${KMS[$TAG]}" "${PROD[22]}") x production's ${PROD[22]})"; fi
done
info "A22" "${KMS[A22]} ms = $(ratio "${KMS[A22]}" "${PROD[22]}") x production's ${PROD[22]}"
if [[ -n "$ADOPT" ]]; then info "ADOPTION" "the line is met at N=22 by:$ADOPT -> 456 makes the best of them the default and runs -g 21 23. 452 stays the production until then"
else info "ADOPTION" "the line ($ADOPT_LINE x A22) is not met: 452 stays the production"; fi
summary_exit
