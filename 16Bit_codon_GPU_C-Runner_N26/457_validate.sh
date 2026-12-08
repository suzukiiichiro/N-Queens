#!/usr/bin/env bash
# 457_validate.sh -- PRODUCTION SWITCH: QMRV_FSC 3 is the default (455's variant b: 454's rule on 456's kernel); -g 21 23 through
#   the .py, the form of 456. No side cell.
#
#   ORDER: static -> nvcc default (S9: == 455's b binary) -> S10 (-DQMRV_FSC=0 == 456's kernel) -> codon ->
#   Y2 (CPU: default == -DQMRV_FSC=0 per record, first Y2_RECORDS records of N=21) -> RS (rowscan, N=21) -> T (CPU: on a slice of
#   each N of 21 .. 25 found here, the default has -DQMRV_FSC=0's results per record; its trips against 455's ratio, a reading)
#   -> G: ./457Py_kernel_maxd16_final -g 21 23 -> the clock and the power of each N -> the verdict.
#
#   HARD: S9, S10, Y2, RS, T; at each N of the -g run the oracle, production's results.bin, the logic line (qmrv_pb=1 qmrv_fsc=3),
#       96 B; no N above 1.05 x 456's (that would be another binary).
#   ADOPTION (set BEFORE the run and printed): all HARD, and kernel_ms <= LINE[N] x 456's at each N: 1.02 (N=21), 1.01 (N=22),
#       0.995 (N=23).  LINE21 / LINE22 / LINE23 change them.
#   REGISTERED (against 456's 27,880.740 / 238,544.281 / 2,088,367.500 ms): G21 0.995 .. 1.020 x (455's b: 1.0082),
#       G22 0.985 .. 1.010 (455's b: 1.0003), G23 0.975 .. 0.995 (456's B23: 0.9872, about 34 min 20 s);
#       at N=23 the SM clock averages >= 1705 MHz at <= 298.0 W (B23: 1710 MHz, 297.1 W; B24: 1709.9 MHz, 296.8 W).
#   G23 above the line with the clock under 1705 MHz = the power margin was not there in this run: production stays 456 and the
#       reading goes back to Suzuki.  The ratio at 456's clock (1688 MHz at N=23) is printed as a reading; it decides nothing.
#
# Run:  bash 457_validate.sh 2>&1 | tee 457_validate_stdout.log     (about 50 minutes: builds and CPU 8, -g 21 23 about 40.
#       GPU=0 stops before the run.)
set -u
REV=457
CU_SRC="${REV}_kernel_maxd16.cu"; PY_SRC="${REV}Py_kernel_maxd16_final.py"; CU_BIN="${REV}_kernel_maxd16"; PY_BIN="${REV}Py_kernel_maxd16_final"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"; CUOBJDUMP="${CUOBJDUMP:-/usr/local/cuda/bin/cuobjdump}"; CODON="${CODON:-codon}"; ARCH="${ARCH:-sm_86}"
GPU="${GPU:-1}"; SASS_CHECK="${SASS_CHECK:-1}"; Y2="${Y2:-1}"; Y2_RECORDS="${Y2_RECORDS:-1000}"; CLK_INTERVAL="${CLK_INTERVAL:-2}"; CPU_TIMEOUT="${CPU_TIMEOUT:-40m}"
NMIN="${NMIN:-21}"; NMAX="${NMAX:-23}"; GROSS="${GROSS:-1.05}"
P_FLAGS="-DQMRV_FSC=0"; OLD_FLAGS="-DQMRV_PB=0 -DQMRV_FSC=0"; ZERO_FLAGS="-DQMRV_PB=0 -DQMRV_FSC=0 -DQMRV_CK2=0 -DQMRV_BITSH=0 -DQMRV_RPOS=0"
QMRV_SHA_B=3b6358fad516d7c9; QMRV_REAL_B=671; PP_SHA_B=55ce75fbe6ddadab
QMRV_SHA_P=f1c8210d933c0cbb; QMRV_REAL_P=638; PP_SHA_P=4986b76340ce5385
PP_SHA_452=480b4248e77204dc; PP_SHA_447=ef50c4f96e24415d
declare -A IN=([21]="constellations_N21_6.bin.soa_ref_361.bin.maxd14only_363.bin.sched394f.bin" [22]="constellations_N22_7.bin.soa_ref_361.bin.maxd14only_363.bin.sched394f.bin" [23]="constellations_N23_7.bin.soa_ref_361.bin.maxd16only_413.bin.sched394f.bin" [24]="constellations_N24_7.bin.soa_ref_361.bin.d16only_415.bin.sched394f.bin" [25]="constellations_N25_7.bin.soa_ref_361.bin.d17only_417.bin.sched394f.bin")
declare -A ORACLE=([21]=314666222712 [22]=2691008701644 [23]=24233937684440 [24]=227514171973736)
declare -A PROD=([21]=27880.740 [22]=238544.281 [23]=2088367.500 [24]=19050656)
declare -A BINSHA=([21]="${SHA21:-aaee8e89}" [22]="${SHA22:-756cffdf}" [23]="${SHA23:-b56eeda5}" [24]=ca1aecec)
declare -A LINE=([21]="${LINE21:-1.02}" [22]="${LINE22:-1.01}" [23]="${LINE23:-0.995}")
declare -A REG_LO=([21]=0.995 [22]=0.985 [23]=0.975); declare -A REG_HI=([21]=1.020 [22]=1.010 [23]=0.995)
declare -A TRIPS=([21]=0.8686 [22]=0.8657 [23]=0.8594 [24]=0.8531 [25]=0.8483)
declare -A EVERY=([21]=4000 [22]=60000 [23]=150000 [24]=400000 [25]=1500000)
CLK_MIN23=1705; PWR_MAX23=298.0; PROD_CLK23=1688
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
# clock / power / temperature over the last <kernel_ms> before <end epoch> in a clk.tsv (3 s trimmed at each end, util >= 99)
clk_stat() { python3 - "$1" "$2" "$3" <<'PYEOF'
import sys, datetime as dt, collections
end = dt.datetime.fromtimestamp(float(sys.argv[2])); kms = float(sys.argv[3])
t0 = end - dt.timedelta(seconds=kms / 1000.0 - 3.0); t1 = end - dt.timedelta(seconds=3.0)
sm = []; pw = []; tc = []
for line in open(sys.argv[1], errors='replace'):
    p = [x.strip() for x in line.split(',')]
    if len(p) < 6: continue
    try:
        t = dt.datetime.strptime(p[0], "%Y/%m/%d %H:%M:%S.%f"); v = [float(x) for x in p[1:6]]
    except ValueError:
        continue
    if t0 <= t <= t1 and v[4] >= 99:
        sm.append(v[0]); pw.append(v[2]); tc.append(v[3])
n = len(sm)
if n == 0: print("nan nan nan 0 -"); sys.exit(0)
c = collections.Counter(int(x) for x in sm)
print("%.1f %.1f %.0f %d %s" % (sum(sm) / n, sum(pw) / n, sum(tc) / n, n, '/'.join("%d:%.0f%%" % (k, 100.0 * c[k] / n) for k in sorted(c))))
PYEOF
}

banner "457: static   (adoption lines, set before the run: N=21 <= ${LINE[21]} x, N=22 <= ${LINE[22]} x, N=23 <= ${LINE[23]} x 456's)"
for f in "$CU_SRC" "$PY_SRC"; do [[ -s "$f" ]] && pass "file_present[$f]" || { fail "file_present[$f]" "missing"; summary_exit; }; done
declare -A INP
INP[21]="$(locate "${IN[21]}")"
[[ -n "${INP[21]}" ]] && pass "input_located[N=21] ${INP[21]}" || { fail "input_located[N=21]" "${IN[21]} not found"; summary_exit; }
grep -q '^REV_TAG:str="457"' "$PY_SRC" && pass "source_rev_tag_is_457" || fail "source_rev_tag_is_457" "REV_TAG is not 457"
grep -q 'CRunnerEntry(17,"./457_kernel_maxd16","NQ_BLOCK=64 NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 "' "$PY_SRC" && pass "source_table_entry_457_binary" || fail "source_table_entry_457_binary" "the maxd17 entry does not name ./457_kernel_maxd16"
grep -q '^## 457' "$PY_SRC" && pass "py_revision_note_present" || fail "py_revision_note_present" "no '## 457 ...' block in the docstring"
grep -q 'rev457' "$CU_SRC" && pass "cu_header_note_present" || fail "cu_header_note_present" "no rev457 note"
ppsha() { gcc -E -P -x c "$@" "$CU_SRC" 2>/dev/null | awk '/^static uint64_t process_queue_mrv\(/{f=1} f{print} f&&/^}/{exit}' | sha256sum | cut -c1-16; }
PB="$(ppsha)"; PP="$(ppsha $P_FLAGS)"; PO="$(ppsha $OLD_FLAGS)"; PZ="$(ppsha $ZERO_FLAGS)"
[[ "$PB" == "$PP_SHA_B" ]] && pass "cu_default_search_text_is_456s_with_FSC3 (sha $PB)" || { fail "cu_default_search_text_is_456s_with_FSC3" "sha $PB, 456 with -DQMRV_FSC=3 is $PP_SHA_B"; summary_exit; }
[[ "$PP" == "$PP_SHA_P" ]] && pass "cu_FSC0_search_text_is_456s (sha $PP)" || { fail "cu_FSC0_search_text_is_456s" "sha $PP, 456 is $PP_SHA_P"; summary_exit; }
[[ "$PO" == "$PP_SHA_452" ]] && pass "cu_PB0_FSC0_search_text_is_452s (sha $PO)" || { fail "cu_PB0_FSC0_search_text_is_452s" "sha $PO, 452 is $PP_SHA_452"; summary_exit; }
[[ "$PZ" == "$PP_SHA_447" ]] && pass "cu_PB0_FSC0_three_zeros_search_text_is_447s (sha $PZ)" || { fail "cu_PB0_FSC0_three_zeros_search_text_is_447s" "sha $PZ, 447 is $PP_SHA_447"; summary_exit; }
grep -q '^#define QMRV_PB 1 ' "$CU_SRC" && grep -q '^#define QMRV_FSC 3 ' "$CU_SRC" && pass "cu_defaults_are_PB_1_FSC_3" || fail "cu_defaults_are_PB_1_FSC_3" "the default of QMRV_PB / QMRV_FSC"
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
elif [[ "$D_SHA" == "$QMRV_SHA_B" && "$D_REAL" == "$QMRV_REAL_B" ]]; then pass "S9_default_qmrv_sass_is_455s_b = the binary of B23 / B24 (sha $D_SHA, real $D_REAL; $FR)"
else fail "S9_default_qmrv_sass_differs_from_455s_b" "sha $D_SHA real $D_REAL, recorded $QMRV_SHA_B / $QMRV_REAL_B ($FR)"; summary_exit; fi
OB="${CU_BIN}_fsc0"; rm -f "$OB"; "$NVCC" -O3 -arch="$ARCH" -lineinfo -Xptxas -v $P_FLAGS -o "$OB" "$CU_SRC" -lcuda > "$LOGDIR/05_nvcc_${REV}_fsc0.log" 2>&1
[[ -x "$OB" ]] || { fail "S10_nvcc_build" "$(grep -i error "$LOGDIR/05_nvcc_${REV}_fsc0.log" | head -3)"; summary_exit; }
"$CUOBJDUMP" -sass "./$OB" > "$LOGDIR/sass/${OB}.txt" 2>&1
read -r O_SHA O_REAL <<< "$(sass_stat "$LOGDIR/sass/${OB}.txt" kernel_qmrv_gpu)"; rm -f "$OB"
if [[ "$SASS_CHECK" != "1" ]]; then info "S10" "not checked"
elif [[ "$O_SHA" == "$QMRV_SHA_P" && "$O_REAL" == "$QMRV_REAL_P" ]]; then pass "S10_FSC0_build_is_456s_kernel (sha $O_SHA, real $O_REAL)"
else fail "S10_FSC0_build_differs_from_456" "sha $O_SHA real $O_REAL, recorded $QMRV_SHA_P / $QMRV_REAL_P"; summary_exit; fi
if [[ -s rev386_validation_helpers.py ]]; then rm -f "$PY_BIN"; "$CODON" build -release "$PY_SRC" > "$LOGDIR/06_codon_${REV}.log" 2>&1
  [[ -x "$PY_BIN" ]] && pass "CB_codon_build[$PY_BIN]" || { fail "CB_codon_build" "$(tail -2 "$LOGDIR/06_codon_${REV}.log")"; summary_exit; }
elif [[ "$GPU" == "1" ]]; then fail "CB_codon_build" "rev386_validation_helpers.py is not in this directory"; summary_exit
else info "CB_codon_build" "skipped (rev386_validation_helpers.py not here; GPU=0)"; fi

banner "Y2 / RS / T (CPU)"
if [[ "$Y2" == "1" ]]; then
  gcc -O2 -fopenmp -x c -o "$LOGDIR/bins/cpu_d" "$CU_SRC" -lm > "$LOGDIR/07_gcc.log" 2>&1; gcc -O2 -fopenmp -x c $P_FLAGS -o "$LOGDIR/bins/cpu_p" "$CU_SRC" -lm >> "$LOGDIR/07_gcc.log" 2>&1
  [[ -x "$LOGDIR/bins/cpu_d" && -x "$LOGDIR/bins/cpu_p" ]] || { fail "gcc_build" "$(grep -m2 error "$LOGDIR/07_gcc.log")"; summary_exit; }
  NQ_LOGIC=qmrv "$LOGDIR/bins/cpu_d" 21 "${INP[21]}" "$LOGDIR/bins/y_d.bin" "$Y2_RECORDS" > "$LOGDIR/y2_d.log" 2>&1
  NQ_LOGIC=qmrv "$LOGDIR/bins/cpu_p" 21 "${INP[21]}" "$LOGDIR/bins/y_p.bin" "$Y2_RECORDS" > "$LOGDIR/y2_p.log" 2>&1
  if [[ -s "$LOGDIR/bins/y_d.bin" ]] && cmp -s "$LOGDIR/bins/y_d.bin" "$LOGDIR/bins/y_p.bin" && grep -q 'qmrv_pb=1 qmrv_fsc=3' "$LOGDIR/y2_d.log" && grep -q 'qmrv_pb=1 qmrv_fsc=0' "$LOGDIR/y2_p.log"; then pass "Y2_cpu_default_equals_FSC0_per_record (first $Y2_RECORDS records of N=21, total_sum=$(field "$LOGDIR/y2_d.log" total_sum); the logic lines say qmrv_fsc=3 / qmrv_fsc=0)"
  else fail "Y2_cpu_default_vs_FSC0" "the per-record outputs differ, or the logic line lacks qmrv_fsc ($(grep -m1 'QMRV-' "$LOGDIR/y2_d.log" | cut -c1-120)) ($LOGDIR/y2_*.log)"; summary_exit; fi
  NQ_LOGIC=rowscan "$LOGDIR/bins/cpu_d" 21 "${INP[21]}" /dev/null > "$LOGDIR/rowscan_N21.log" 2>&1
  grep -q 'table_ne_masks=0 verdict=OK' "$LOGDIR/rowscan_N21.log" && pass "RS_rowscan_N21 ($(grep -o 'records=[0-9]*' "$LOGDIR/rowscan_N21.log" | head -1), table_ne_masks=0)" || { fail "RS_rowscan_N21" "$(tail -1 "$LOGDIR/rowscan_N21.log" | cut -c1-160)"; summary_exit; }
  gcc -O2 -x c -DQMRV_STATS -o "$LOGDIR/bins/cpu_sd" "$CU_SRC" -lm >> "$LOGDIR/07_gcc.log" 2>&1; gcc -O2 -x c -DQMRV_STATS $P_FLAGS -o "$LOGDIR/bins/cpu_sp" "$CU_SRC" -lm >> "$LOGDIR/07_gcc.log" 2>&1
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
    ( NQ_LOGIC=qmrv timeout "$CPU_TIMEOUT" "$LOGDIR/bins/cpu_sp" "$n" "$LOGDIR/bins/slice_N$n.bin" "$LOGDIR/bins/s${n}_p.bin" > "$LOGDIR/cpu_N${n}_fsc0.log" 2>&1 ) &
    ( NQ_LOGIC=qmrv timeout "$CPU_TIMEOUT" "$LOGDIR/bins/cpu_sd" "$n" "$LOGDIR/bins/slice_N$n.bin" "$LOGDIR/bins/s${n}_d.bin" > "$LOGDIR/cpu_N${n}_d.log" 2>&1 ) &
  done
  wait
  for n in 21 22 23 24 25; do
    [[ -n "${INP[$n]:-}" ]] || continue
    recs=$(( $(stat -c %s "$LOGDIR/bins/slice_N$n.bin" 2>/dev/null || echo 0) / 28 ))
    tp="$(field "$LOGDIR/cpu_N${n}_fsc0.log" trips)"; td="$(field "$LOGDIR/cpu_N${n}_d.log" trips)"
    if [[ -z "$tp" || -z "$td" ]]; then
      if grep -q 'QMRV-\|OVERFLOW' "$LOGDIR/cpu_N${n}_d.log"; then fail "T[N=$n]_default_stopped" "$(grep -m1 'QMRV-\|OVERFLOW' "$LOGDIR/cpu_N${n}_d.log" | cut -c1-160)"
      elif [[ "$n" == "21" ]]; then fail "T[N=21]_no_reading" "not finished within $CPU_TIMEOUT"
      else info "T[N=$n]" "not finished within $CPU_TIMEOUT ($recs records): no reading"; fi
    elif [[ -s "$LOGDIR/bins/s${n}_d.bin" ]] && cmp -s "$LOGDIR/bins/s${n}_p.bin" "$LOGDIR/bins/s${n}_d.bin"; then
      TR="$(ratio "$td" "$tp")"
      pass "T[N=$n] default == FSC0 per record ($recs records, every ${EVERY[$n]}-th, total_sum=$(field "$LOGDIR/cpu_N${n}_d.log" total_sum)); trips $TR x 456's (455: ${TRIPS[$n]})"
      if band "$TR" "$(awk -v t="${TRIPS[$n]}" 'BEGIN{printf "%.4f", t-0.01}')" "$(awk -v t="${TRIPS[$n]}" 'BEGIN{printf "%.4f", t+0.01}')"; then :; else info "T[N=$n]_trips_reading" "$TR is not within 0.01 of 455's ${TRIPS[$n]} (the slice may differ; the per-record results are equal)"; fi
    else fail "T[N=$n]_default_vs_FSC0" "the per-record outputs differ ($LOGDIR/cpu_N${n}_*.log)"; fi
  done
  [[ "$HARDFAIL" -gt 0 ]] && summary_exit
else info "Y2" "left out (Y2=0)"; fi
if [[ "$GPU" != "1" ]]; then info "GPU" "GPU=0: stopping before the run"; summary_exit; fi

apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr -d ' ')"; [[ -z "$apps" ]] || { fail "G_gpu_empty_before" "compute process(es) present: $apps"; summary_exit; }
banner "GPU: ./$PY_BIN -g $NMIN $NMAX"
printf 'cell\tN\tbinary\tkernel_ms\ttotal_sum\tresults_sha\tover_456\tsm_mhz\tpower_w\ttemp_c\tclk_samples\n' > "$TSV"
CL="${REV}_crunner_logs"; [[ -d "$CL" ]] && mv "$CL" "${CL}.before_${TS}"
echo "time,sm_mhz,mem_mhz,power_w,temp_c,util_pct" > "$LOGDIR/clk.tsv"
( while true; do nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader,nounits 2>/dev/null; sleep "$CLK_INTERVAL"; done ) >> "$LOGDIR/clk.tsv" 2>/dev/null &
CLK_PID=$!; G_START="$(date -Is)"; touch "$LOGDIR/.g_start"
"./$PY_BIN" -g "$NMIN" "$NMAX" > "$LOGDIR/g_stdout.log" 2>&1; G_RC=$?
kill "$CLK_PID" 2>/dev/null; wait "$CLK_PID" 2>/dev/null || true; CLK_PID=""
cp -rp "$CL" "$LOGDIR/" 2>/dev/null || true
grep -E '^ *2[0-9]:' "$LOGDIR/g_stdout.log" | sed 's/^/      /'
[[ "$G_RC" == "0" ]] && pass "G_run_rc0 (started $G_START)" || fail "G_run_rc" "rc=$G_RC ($(tail -1 "$LOGDIR/g_stdout.log" | cut -c1-160))"
if grep -qE 'crunner-input-missing|crunner-unsupported|count-mismatch' "$CL/dispatch.log" 2>/dev/null; then fail "G_dispatch_log" "$(grep -E 'crunner-input-missing|crunner-unsupported|count-mismatch' "$CL/dispatch.log" | head -1 | cut -c1-200)"; fi
declare -A GMS=(); declare -A GR=(); declare -A GSM=(); declare -A GPW=()
for n in $(seq "$NMIN" "$NMAX"); do
  lg="$CL/crunner_${CU_BIN}_N${n}.log"; T="G${n}"
  [[ -s "$lg" ]] || { fail "$T" "no $lg"; continue; }
  kms="$(field "$lg" kernel_ms)"; tot="$(field "$lg" total_sum)"
  out="$(ls -t /tmp/crunner_N${n}_results_reordered.bin /tmp/crunner_N${n}_results.bin 2>/dev/null | head -1)"; sha="-"
  [[ -n "$out" && "$out" -nt "$LOGDIR/.g_start" ]] && sha="$(sha256sum "$out" | cut -c1-16)"
  R="$(ratio "${kms:-0}" "${PROD[$n]:-0}")"
  read -r c_sm c_pw c_tc c_n c_hist <<< "$(clk_stat "$LOGDIR/clk.tsv" "$(stat -c %Y "$lg")" "${kms:-0}")"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$T" "$n" "$CU_BIN" "${kms:-?}" "${tot:-?}" "$sha" "$R" "$c_sm" "$c_pw" "$c_tc" "$c_n" >> "$TSV"
  if [[ -n "$kms" && "$tot" == "${ORACLE[$n]}" ]] && grep -q '\[gpu-run-correctness\] MATCH' "$lg" && grep -q '\[gpu-config\] BLOCK=64 MAX_BLOCKS=1120 ' "$lg" && grep -q '\[gpu-logic\].*logic=qmrv .*qmrv_poploop=2 .*qmrv_idem=1 qmrv_noundo=1 qmrv_twocf=1 .*qmrv_posb=1 qmrv_slk=0 qmrv_pb=1 qmrv_fsc=3' "$lg" && grep -q 'local_bytes_per_thread=96 ' "$lg"; then
    pass "$T [N=$n, qmrv, 64x1120, pb=1 fsc=3, 96 B] kernel_ms=$kms ($(hms "$kms")) total_sum=$tot MATCH = $R x 456's ${PROD[$n]}"; GMS[$n]="$kms"; GR[$n]="$R"; GSM[$n]="$c_sm"; GPW[$n]="$c_pw"
  else fail "$T" "total_sum=${tot:-?} (oracle ${ORACLE[$n]}), kernel_ms=${kms:-?}, or the log lacks MATCH / 64x1120 / qmrv_pb=1 qmrv_fsc=3 / 96 B ($lg)"; continue; fi
  info "${T}_clock" "SM $c_sm MHz ($c_hist), $c_pw W, $c_tc C ($c_n samples)"
  [[ "${sha:0:8}" == "${BINSHA[$n]}" ]] && pass "${T}_results_sha_is_productions (${sha:0:8})" || fail "${T}_results_sha" "${sha} ($out), production's is ${BINSHA[$n]}"
  if [[ -n "${REG_LO[$n]:-}" ]]; then if band "$R" "${REG_LO[$n]}" "${REG_HI[$n]}"; then pass "P_${T}_in_band ($R, registered ${REG_LO[$n]} .. ${REG_HI[$n]})"; else info "P_${T}_outside_statement" "$R (registered ${REG_LO[$n]} .. ${REG_HI[$n]})"; fi; fi
  if le "$R" "$GROSS"; then :; else fail "${T}_far_slower_than_456" "$R x 456 (> $GROSS): is this the registered binary?"; fi
done
if [[ -n "${GMS[23]:-}" && "${GSM[23]}" != "nan" ]]; then
  if le "$CLK_MIN23" "${GSM[23]}" && le "${GPW[23]}" "$PWR_MAX23"; then pass "P_G23_clock_and_power (SM ${GSM[23]} MHz >= $CLK_MIN23, ${GPW[23]} W <= $PWR_MAX23)"; else info "P_G23_clock_outside_statement" "SM ${GSM[23]} MHz, ${GPW[23]} W (registered >= $CLK_MIN23 MHz at <= $PWR_MAX23 W)"; fi
  info "G23_at_456s_clock" "$(awk -v r="${GR[23]}" -v c="${GSM[23]}" -v p="$PROD_CLK23" 'BEGIN{printf "%.4f", r*c/p}') x 456's (G23 x ${GSM[23]} / $PROD_CLK23 MHz; a reading, the verdict does not use it)"
fi

banner "Verdict   (lines: N=21 <= ${LINE[21]}, N=22 <= ${LINE[22]}, N=23 <= ${LINE[23]} x 456's)"
MET=1
for n in $(seq "$NMIN" "$NMAX"); do
  ln="${LINE[$n]:-}"; [[ -n "$ln" ]] || { info "ADOPT[N=$n]" "no line for this N: not judged"; continue; }
  if [[ -n "${GR[$n]:-}" ]] && le "${GR[$n]}" "$ln"; then info "ADOPT[N=$n]" "${GR[$n]} <= $ln"; else info "ADOPT[N=$n]" "${GR[$n]:-no run} : NOT <= $ln"; MET=0; fi
done
[[ "${#GMS[@]}" -eq "$(( NMAX - NMIN + 1 ))" ]] || MET=0
if [[ "$HARDFAIL" -eq 0 && "$MET" == "1" ]]; then info "ADOPTION_RULE_MET" "457 is production for N=$NMIN .. $NMAX: $(for n in $(seq "$NMIN" "$NMAX"); do printf 'N=%s %s ms (%s)  ' "$n" "${GMS[$n]}" "$(hms "${GMS[$n]}")"; done)"
else info "ADOPTION_RULE_NOT_MET" "production stays 456"
  if [[ "$HARDFAIL" -eq 0 && -n "${GR[23]:-}" && "${GSM[23]:-nan}" != "nan" ]] && ! le "${GR[23]}" "${LINE[23]}" && ! le "$CLK_MIN23" "${GSM[23]}"; then info "READING" "G23 is above its line with the SM clock at ${GSM[23]} MHz (< $CLK_MIN23): the power margin was not there in this run. The decision goes back to Suzuki."; fi
fi
summary_exit
