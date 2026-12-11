#!/usr/bin/env bash
# 466_validate.sh -- PRODUCTION SWITCH, counted off the machine: QMRV_ORDER_CR 1 -- the centre of the tie order by the record's rows (a record
#   with more than 15 rows takes the depth rows - 7: 16 rows 9, 17 rows 10, 18 rows 11; up to 15 rows the centre stays 8, so N=21 and N=22
#   keep 463's tree). Only the table that the record set-up writes changes: a trip's instructions are 463's, text for text.
#   ORDER: static -> nvcc default (S9: == the SASS counted beforehand) -> nvcc Y = -DQMRV_ORDER_CR=0 (S10: == 463's kernel) -> codon ->
#   Y2 (CPU: the default == Y a record AND in every counter, the first Y2_RECORDS of N=21) -> RS (rowscan N=21) -> T (samples of
#   N=21 .. 25: a record's result the same; N=21, 22 every counter the same; N=23, 24, 25 the trips those counted on 12/11 with C = 9, 10,
#   11) -> two warm-up runs (not read) -> the N=21 cells Y N N Y (each binary run directly at 64 x 1120) -> ./466Py_kernel_maxd16_final
#   -g 21 23.
#   HARD: the search texts, S9, S10, Y2, RS, T (N=21 must be there; the trips of N=23 .. 25 where there is a reading); every cell and every N
#       of -g: rc, the oracle, MATCH, production's results.bin, the switches in the [gpu-logic] line (and 96 B for -g).
#   REGISTERED: N / Y in the N=21 cells 0.997 .. 1.003. -g against 463's values: N=21 0.990 .. 1.005, N=22 0.993 .. 1.003,
#       N=23 0.990 .. 0.998 (the trips 0.9947). Outside: INFO.
#   LINE (set before the run): all HARD, N=21 and N=22 <= 1.005 x 463's (not slower), N=23 <= 0.998 x 463's -> production = 466.
#
# Run:  bash 466_validate.sh 2>&1 | tee 466_validate_stdout.log     (about 45 minutes: builds and CPU 9, the warm-ups and the cells 3,
#       -g 21 23 about 32.  GPU=0 stops before the GPU.)
set -u
REV=466
CU_SRC="${REV}_kernel_maxd16.cu"; PY_SRC="${REV}Py_kernel_maxd16_final.py"; CU_BIN="${REV}_kernel_maxd16"; PY_BIN="${REV}Py_kernel_maxd16_final"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"; CUOBJDUMP="${CUOBJDUMP:-/usr/local/cuda/bin/cuobjdump}"; CODON="${CODON:-codon}"; ARCH="${ARCH:-sm_86}"
GPU="${GPU:-1}"; SASS_CHECK="${SASS_CHECK:-1}"; Y2="${Y2:-1}"; Y2_RECORDS="${Y2_RECORDS:-2000}"; CLK_INTERVAL="${CLK_INTERVAL:-2}"; CPU_TIMEOUT="${CPU_TIMEOUT:-40m}"
G_LAST="${G_LAST:-23}"; LINE23="${LINE23:-0.998}"; SLOW="${SLOW:-1.005}"
Y_FLAGS="-DQMRV_ORDER_CR=0"                                                         # 463's kernel: the centre is 8 for every record
C12_FLAGS="-DQMRV_ORDER_CD=6"                                                       # CPU only, a reading: the centre one depth deeper (18 rows: 12)
QMRV_SHA_N=e806f2598c35f1e1; QMRV_REAL_N=602; PP_SHA_N=97f84b974f777e03          # counted with nvcc 13.0.88 off the machine
QMRV_SHA_Y=93c65337e78ea439; QMRV_REAL_Y=588; PP_SHA_Y=9cc726561ebb888e          # 463's kernel
SW_463="qmrv_vn=1 qmrv_hq=1 qmrv_pz=2 qmrv_pv=1 qmrv_one=1 qmrv_mk=2 qmrv_kp=0"
declare -A SW_CELL=([N]="$SW_463 qmrv_ocr=1 qmrv_ocd=7" [Y]="$SW_463 qmrv_ocr=0 qmrv_ocd=7")
declare -A IN=([21]="constellations_N21_6.bin.soa_ref_361.bin.maxd14only_363.bin.sched394f.bin" [22]="constellations_N22_7.bin.soa_ref_361.bin.maxd14only_363.bin.sched394f.bin" [23]="constellations_N23_7.bin.soa_ref_361.bin.maxd16only_413.bin.sched394f.bin" [24]="constellations_N24_7.bin.soa_ref_361.bin.d16only_415.bin.sched394f.bin" [25]="constellations_N25_7.bin.soa_ref_361.bin.d17only_417.bin.sched394f.bin")
declare -A ORACLE=([21]=314666222712 [22]=2691008701644 [23]=24233937684440)
declare -A PROD=([21]=22261.240 [22]=188578.906 [23]=1636390.625)                 # 463's
declare -A BINSHA=([21]="${SHA21:-aaee8e89}" [22]="${SHA22:-756cffdf}" [23]="${SHA23:-b56eeda5}")
declare -A G_LO=([21]=0.990 [22]=0.993 [23]=0.990); declare -A G_HI=([21]=1.005 [22]=1.003 [23]=0.998)
declare -A EVERY=([21]=4000 [22]=60000 [23]=150000 [24]=400000 [25]=1500000)
declare -A TRIPS_Y=([21]=291298852 [22]=174272147 [23]=598061237 [24]=2001407585 [25]=5409955861)   # 465's T step and 465_count_order_c.sh, C=8
declare -A TRIPS_N=([21]=291298852 [22]=174272147 [23]=594902907 [24]=1978927992 [25]=5282497640)   # 465_count_order_c.sh: C = 8, 8, 9, 10, 11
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
    rm -rf "$LOGDIR/bins" 2>/dev/null; rm -f "${CU_BIN}_cell_Y" 2>/dev/null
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

banner "466: static   (line, set before the run: N=21, N=22 <= $SLOW x 463's; N=23 <= $LINE23 x 463's)"
for f in "$CU_SRC" "$PY_SRC"; do [[ -s "$f" ]] && pass "file_present[$f]" || { fail "file_present[$f]" "missing"; summary_exit; }; done
declare -A INP
for n in 21 22 23; do
  INP[$n]="$(locate "${IN[$n]}")"
  if [[ -n "${INP[$n]}" ]]; then pass "input_located[N=$n] ${INP[$n]}"
  elif [[ "$n" -le "$G_LAST" ]]; then fail "input_located[N=$n]" "${IN[$n]} not found"; summary_exit
  else info "input_located[N=$n]" "${IN[$n]} not found"; fi
done
grep -q '^REV_TAG:str="466"' "$PY_SRC" && pass "source_rev_tag_is_466" || fail "source_rev_tag_is_466" "REV_TAG is not 466"
grep -q 'CRunnerEntry(17,"./466_kernel_maxd16","NQ_BLOCK=64 NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 "' "$PY_SRC" && pass "source_table_entry_466_binary" || fail "source_table_entry_466_binary" "the maxd17 entry does not name ./466_kernel_maxd16"
grep -q '^A10G_FINAL_DEFAULT_MAX_BLOCKS:int=1120 ' "$PY_SRC" && pass "py_default_shape_is_1120" || fail "py_default_shape_is_1120" "A10G_FINAL_DEFAULT_MAX_BLOCKS is not 1120"
awk '/^import gpu$/{exit} {print}' "$PY_SRC" | grep -q '466' && pass "py_revision_note_present (466 is named in the docstrings)" || fail "py_revision_note_present" "the text before 'import gpu' does not name 466"
grep -q 'rev466' "$CU_SRC" && pass "cu_header_note_present" || fail "cu_header_note_present" "no rev466 note"
ppsha() { gcc -E -P -x c "$@" "$CU_SRC" 2>/dev/null | awk '/^static uint64_t process_queue_mrv\(/{f=1} f{print} f&&/^}/{exit}' | sha256sum | cut -c1-16; }
PN="$(ppsha)"; PY_="$(ppsha $Y_FLAGS)"
[[ "$PN" == "$PP_SHA_N" ]] && pass "cu_default_search_text_is_what_was_counted (sha $PN)" || { fail "cu_default_search_text" "sha $PN, the text that was counted is $PP_SHA_N"; summary_exit; }
[[ "$PY_" == "$PP_SHA_Y" ]] && pass "cu_Y_search_text_is_what_was_counted (sha $PY_)" || { fail "cu_Y_search_text" "sha $PY_, the text that was counted is $PP_SHA_Y"; summary_exit; }
ok=1; for sw in "ORDER 1" "ORDER_C 8" "ORDER_CR 1" "ORDER_CD 7" "KP 0" "HQ 1" "PZ 2" "VN 1" "PV 1" "ONE 1" "MK 2"; do grep -q "^#define QMRV_${sw} " "$CU_SRC" || { ok=0; fail "cu_default_QMRV_${sw// /_}" "no '#define QMRV_${sw} '"; }; done
[[ "$ok" == "1" ]] && pass "cu_switches_default (ORDER 1, ORDER_C 8, ORDER_CR 1, ORDER_CD 7; KP 0; 463's HQ 1, PZ 2, VN 1, PV 1, ONE 1, MK 2)"
[[ "$HARDFAIL" -gt 0 ]] && summary_exit
mkdir -p "$LOGDIR/sass" "$LOGDIR/bins"; pass "logdir_created[$LOGDIR]"
{ echo "=== $REV env (pre) $(date -Is) ==="; nvidia-smi 2>&1; "$NVCC" --version 2>&1; gcc --version 2>&1 | head -1; for n in 21 22 23 24 25; do f="$(locate "${IN[$n]}")"; [[ -n "$f" ]] && ls -lL "$f"; done; } > "$LOGDIR/00_env_pre.txt" 2>&1

banner "Building"
frame_of() { grep -A2 'Function properties for _Z15kernel_qmrv_gpu' "$1" | tr '\n' ' ' | grep -o '[0-9]* bytes stack frame, [0-9]* bytes spill stores.*Used [0-9]* registers' | sed 's/, [0-9]* bytes spill loads ptxas info *: /, /'; }
declare -A CELL_BIN=([N]="$CU_BIN" [Y]="${CU_BIN}_cell_Y"); declare -A CELL_FLAGS=([N]="" [Y]="$Y_FLAGS")
declare -A C_SHA=(); declare -A C_REAL=(); declare -A C_OPS=()
for c in N Y; do
  cb="${CELL_BIN[$c]}"; rm -f "$cb"; "$NVCC" -O3 -arch="$ARCH" -lineinfo -Xptxas -v ${CELL_FLAGS[$c]} -o "$cb" "$CU_SRC" -lcuda > "$LOGDIR/05_nvcc_${REV}_${c}.log" 2>&1
  [[ -x "$cb" ]] && pass "nvcc_build[$cb]" || { fail "nvcc_build[$cb]" "$(grep -i error "$LOGDIR/05_nvcc_${REV}_${c}.log" | head -3)"; summary_exit; }
  "$CUOBJDUMP" -sass "./$cb" > "$LOGDIR/sass/${cb}.txt" 2>&1
  read -r s_sha s_real <<< "$(sass_stat "$LOGDIR/sass/${cb}.txt" kernel_qmrv_gpu)"; C_SHA[$c]="$s_sha"; C_REAL[$c]="$s_real"; C_OPS[$c]="$(sass_ops "$LOGDIR/sass/${cb}.txt" kernel_qmrv_gpu)"
done
FR="$(frame_of "$LOGDIR/05_nvcc_${REV}_N.log")"; FRY="$(frame_of "$LOGDIR/05_nvcc_${REV}_Y.log")"
if [[ "$SASS_CHECK" != "1" ]]; then info "S9 / S10" "not checked (SASS_CHECK=$SASS_CHECK): default ${C_SHA[N]} ${C_REAL[N]}, Y ${C_SHA[Y]} ${C_REAL[Y]}"
else
  if [[ "${C_SHA[N]}" == "$QMRV_SHA_N" && "${C_REAL[N]}" == "$QMRV_REAL_N" ]]; then pass "S9_default_qmrv_sass_is_what_was_counted (sha ${C_SHA[N]}, real ${C_REAL[N]}; $FR)"
  else fail "S9_default_qmrv_sass_differs_from_what_was_counted" "sha ${C_SHA[N]} real ${C_REAL[N]}, counted $QMRV_SHA_N / $QMRV_REAL_N ($FR)"; summary_exit; fi
  if [[ "${C_SHA[Y]}" == "$QMRV_SHA_Y" && "${C_REAL[Y]}" == "$QMRV_REAL_Y" ]]; then pass "S10_Y_build_is_463s_kernel (sha ${C_SHA[Y]}, real ${C_REAL[Y]}; $FRY)"
  else fail "S10_Y_build_differs_from_463" "sha ${C_SHA[Y]} real ${C_REAL[Y]}, 463 is $QMRV_SHA_Y / $QMRV_REAL_Y ($FRY)"; summary_exit; fi
fi
info "ops" "the default against Y (463's kernel): $(ops_delta "${C_OPS[Y]}" "${C_OPS[N]}")   (all of it in the record set-up)"
if [[ -s rev386_validation_helpers.py ]]; then rm -f "$PY_BIN"; "$CODON" build -release "$PY_SRC" > "$LOGDIR/06_codon_${REV}.log" 2>&1
  [[ -x "$PY_BIN" ]] && pass "CB_codon_build[$PY_BIN]" || { fail "CB_codon_build" "$(tail -2 "$LOGDIR/06_codon_${REV}.log")"; summary_exit; }
elif [[ "$GPU" == "1" ]]; then fail "CB_codon_build" "rev386_validation_helpers.py is not in this directory"; summary_exit
else info "CB_codon_build" "skipped (rev386_validation_helpers.py not here; GPU=0)"; fi

banner "Y2 / RS / T (CPU): the default against Y (463's kernel) -- a record's result always the same; up to 15 rows every counter too"
trips_of() { grep -o 'trips=[0-9]*' "$1" 2>/dev/null | head -1 | cut -d= -f2; }
stats_of() { grep -m1 '^\[qmrv-stats\]' "$1" 2>/dev/null; }
same_run() { [[ -s "$1" ]] && cmp -s "$1" "$2" && [[ -n "$(stats_of "$3")" && "$(stats_of "$3")" == "$(stats_of "$4")" ]]; }     # <out a> <out b> <log a> <log b>
if [[ "$Y2" == "1" ]]; then
  gcc -O2 -x c -DQMRV_STATS -o "$LOGDIR/bins/cpu_sn" "$CU_SRC" -lm > "$LOGDIR/07_gcc.log" 2>&1; gcc -O2 -x c -DQMRV_STATS $Y_FLAGS -o "$LOGDIR/bins/cpu_sy" "$CU_SRC" -lm >> "$LOGDIR/07_gcc.log" 2>&1
  gcc -O2 -x c -DQMRV_STATS $C12_FLAGS -o "$LOGDIR/bins/cpu_s12" "$CU_SRC" -lm >> "$LOGDIR/07_gcc.log" 2>&1
  [[ -x "$LOGDIR/bins/cpu_sn" && -x "$LOGDIR/bins/cpu_sy" && -x "$LOGDIR/bins/cpu_s12" ]] || { fail "gcc_build" "$(grep -m2 error "$LOGDIR/07_gcc.log")"; summary_exit; }
  T0=$(date +%s)
  ( NQ_LOGIC=qmrv "$LOGDIR/bins/cpu_sn" 21 "${INP[21]}" "$LOGDIR/bins/y_n.bin" "$Y2_RECORDS" > "$LOGDIR/y2_n.log" 2>&1 ) &
  ( NQ_LOGIC=qmrv "$LOGDIR/bins/cpu_sy" 21 "${INP[21]}" "$LOGDIR/bins/y_y.bin" "$Y2_RECORDS" > "$LOGDIR/y2_y.log" 2>&1 ) &
  wait
  td="$(trips_of "$LOGDIR/y2_y.log")"
  if same_run "$LOGDIR/bins/y_y.bin" "$LOGDIR/bins/y_n.bin" "$LOGDIR/y2_y.log" "$LOGDIR/y2_n.log" && grep -q "qmrv_ocr=1" "$LOGDIR/y2_n.log" && grep -q "qmrv_ocr=0" "$LOGDIR/y2_y.log"; then
    pass "Y2_cpu_default_equals_Y_per_record_and_in_every_counter (first $Y2_RECORDS records of N=21, total_sum=$(field "$LOGDIR/y2_y.log" total_sum), trips $td; $(( $(date +%s) - T0 )) s)"
    [[ "$td" == "408726258" ]] && pass "Y2_trips_are_463s (408726258)" || info "Y2_trips" "$td (463's validation had 408726258 on the first 2000 records)"
  else fail "Y2_cpu_default_vs_Y" "the per-record outputs or the counters differ, a run did not finish, or a logic line lacks its qmrv_ocr. $(grep -m1 'QMRV-' "$LOGDIR/y2_n.log" | cut -c1-120) ($LOGDIR/y2_*.log)"; summary_exit; fi
  gcc -O2 -x c -o "$LOGDIR/bins/cpu_d" "$CU_SRC" -lm >> "$LOGDIR/07_gcc.log" 2>&1
  NQ_LOGIC=rowscan "$LOGDIR/bins/cpu_d" 21 "${INP[21]}" /dev/null > "$LOGDIR/rowscan_N21.log" 2>&1
  grep -q 'table_ne_masks=0 verdict=OK' "$LOGDIR/rowscan_N21.log" && pass "RS_rowscan_N21 ($(grep -o 'records=[0-9]*' "$LOGDIR/rowscan_N21.log" | head -1), $(grep -o 'max_rows=[0-9]* max_pos=[0-9]*' "$LOGDIR/rowscan_N21.log" | head -1), table_ne_masks=0)" || { fail "RS_rowscan_N21" "$(tail -1 "$LOGDIR/rowscan_N21.log" | cut -c1-160)"; summary_exit; }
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
    ( NQ_LOGIC=qmrv timeout "$CPU_TIMEOUT" "$LOGDIR/bins/cpu_sy" "$n" "$LOGDIR/bins/slice_N$n.bin" "$LOGDIR/bins/s${n}_y.bin" > "$LOGDIR/cpu_N${n}_y.log" 2>&1 ) &
    ( NQ_LOGIC=qmrv timeout "$CPU_TIMEOUT" "$LOGDIR/bins/cpu_sn" "$n" "$LOGDIR/bins/slice_N$n.bin" "$LOGDIR/bins/s${n}_n.bin" > "$LOGDIR/cpu_N${n}_n.log" 2>&1 ) &
    [[ "$n" == "25" ]] && ( NQ_LOGIC=qmrv timeout "$CPU_TIMEOUT" "$LOGDIR/bins/cpu_s12" "$n" "$LOGDIR/bins/slice_N$n.bin" "$LOGDIR/bins/s${n}_12.bin" > "$LOGDIR/cpu_N${n}_12.log" 2>&1 ) &
  done
  wait
  for n in 21 22 23 24 25; do
    [[ -n "${INP[$n]:-}" ]] || continue
    recs=$(( $(wc -c < "$LOGDIR/bins/slice_N$n.bin" 2>/dev/null || echo 0) / 28 ))
    ty="$(trips_of "$LOGDIR/cpu_N${n}_y.log")"; tn="$(trips_of "$LOGDIR/cpu_N${n}_n.log")"
    if [[ "$recs" -eq 0 ]]; then info "T[N=$n]" "the sample is empty: no reading"
    elif [[ -z "$ty" || -z "$tn" ]]; then
      if grep -q 'MRV-\|OVERFLOW' "$LOGDIR/cpu_N${n}_n.log" "$LOGDIR/cpu_N${n}_y.log"; then fail "T[N=$n]_stopped" "$(grep -h -m1 'MRV-\|OVERFLOW' "$LOGDIR/cpu_N${n}_n.log" "$LOGDIR/cpu_N${n}_y.log" | head -1 | cut -c1-160)"
      elif [[ "$n" == "21" ]]; then fail "T[N=21]_no_reading" "not finished within $CPU_TIMEOUT"
      else info "T[N=$n]" "not finished within $CPU_TIMEOUT ($recs records): no reading"; fi
    elif ! cmp -s "$LOGDIR/bins/s${n}_y.bin" "$LOGDIR/bins/s${n}_n.bin"; then fail "T[N=$n]_default_vs_Y" "the per-record outputs differ ($LOGDIR/cpu_N${n}_*.log)"
    elif [[ "$n" -le 22 ]]; then
      if same_run "$LOGDIR/bins/s${n}_y.bin" "$LOGDIR/bins/s${n}_n.bin" "$LOGDIR/cpu_N${n}_y.log" "$LOGDIR/cpu_N${n}_n.log"; then
        pass "T[N=$n] default == Y per record and in every counter ($recs records, every ${EVERY[$n]}-th, total_sum=$(field "$LOGDIR/cpu_N${n}_y.log" total_sum), trips $ty)"
      else fail "T[N=$n]_default_vs_Y" "the counters differ (trips $tn / $ty): a record of N=$n has more than 15 rows? ($LOGDIR/cpu_N${n}_*.log)"; fi
    else
      r_="$(ratio "$tn" "$ty")"
      if [[ "$tn" == "${TRIPS_N[$n]}" ]]; then pass "T[N=$n] default == Y per record; trips $tn / $ty = $r_ ($recs records, every ${EVERY[$n]}-th): what was counted on 12/11"
      else fail "T[N=$n]_trips_are_not_what_was_counted" "trips $tn / $ty = $r_; counted ${TRIPS_N[$n]} / ${TRIPS_Y[$n]} ($LOGDIR/cpu_N${n}_n.log)"; fi
    fi
    [[ -n "$ty" && "$ty" != "${TRIPS_Y[$n]}" ]] && info "T[N=$n]_Y_trips" "$ty (465's T step had ${TRIPS_Y[$n]})"
    if [[ "$n" == "25" ]]; then
      t12="$(trips_of "$LOGDIR/cpu_N${n}_12.log")"
      if [[ -n "$t12" && -n "$ty" ]] && cmp -s "$LOGDIR/bins/s${n}_y.bin" "$LOGDIR/bins/s${n}_12.bin"; then info "T[N=25]_centre_12" "QMRV_ORDER_CD 6 (18 rows: the centre 12): trips $t12 / $ty = $(ratio "$t12" "$ty")   (the default, centre 11: ${r_:-?})"
      else info "T[N=25]_centre_12" "no reading ($LOGDIR/cpu_N${n}_12.log)"; fi
    fi
  done
  [[ "$HARDFAIL" -gt 0 ]] && summary_exit
else info "Y2" "left out (Y2=0)"; fi
if [[ "$GPU" != "1" ]]; then info "GPU" "GPU=0: stopping before the GPU"; summary_exit; fi

apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr -d ' ')"; [[ -z "$apps" ]] || { fail "G_gpu_empty_before" "compute process(es) present: $apps"; summary_exit; }
echo "time,sm_mhz,mem_mhz,power_w,temp_c,util_pct" > "$LOGDIR/clk.tsv"
( while true; do nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader,nounits 2>/dev/null; sleep "$CLK_INTERVAL"; done ) >> "$LOGDIR/clk.tsv" 2>/dev/null &
CLK_PID=$!
printf 'cell\tN\tbinary\tkernel_ms\ttotal_sum\tresults_sha\tsm_mhz\tpower_w\ttemp_c\tclk_samples\n' > "$TSV"
declare -A CMS=()
# run_cell <name> <N> <N|Y>: the binary run directly; CMS[name] is set when every check holds
run_cell() {
  local name="$1" n="$2" c="$3"; local cb="${CELL_BIN[$c]}" lg="$LOGDIR/cell_${name}.log" out="/tmp/${REV}_cell_${name}_results.bin" kms tot sha rc c_sm c_pw c_tc c_n c_hist
  rm -f "$out"
  env -u NQ_REC_OUT NQ_MAX_BLOCKS=1120 NQ_BLOCK=64 NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 "./$cb" "$n" "${INP[$n]}" "$out" "${ORACLE[$n]}" > "$lg" 2>&1; rc=$?
  kms="$(field "$lg" kernel_ms)"; tot="$(field "$lg" total_sum)"; sha="-"; [[ -s "$out" ]] && sha="$(sha256sum "$out" | cut -c1-16)"; rm -f "$out"
  read -r c_sm c_pw c_tc c_n c_hist <<< "$(clk_stat "$LOGDIR/clk.tsv" "$(stat -c %Y "$lg")" "${kms:-0}")"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$name" "$n" "$cb" "${kms:-?}" "${tot:-?}" "$sha" "$c_sm" "$c_pw" "$c_tc" "$c_n" >> "$TSV"
  if [[ "$rc" == "0" && -n "$kms" && "$tot" == "${ORACLE[$n]}" && "${sha:0:8}" == "${BINSHA[$n]}" ]] && grep -q '\[gpu-run-correctness\] MATCH' "$lg" && grep -q '\[gpu-config\] BLOCK=64 MAX_BLOCKS=1120 ' "$lg" && grep -q "\[gpu-logic\].*${SW_CELL[$c]}" "$lg"; then
    CMS[$name]="$kms"; pass "cell_${name} [N=$n, $c] kernel_ms=$kms ($(hms "$kms")) MATCH, production's results.bin (SM $c_sm MHz, $c_pw W, $c_tc C)"
  else fail "cell_${name}" "rc=$rc total_sum=${tot:-?} (oracle ${ORACLE[$n]}) kernel_ms=${kms:-?} results sha ${sha} (production's ${BINSHA[$n]}), or no MATCH / 64x1120 / '${SW_CELL[$c]}' ($lg)"; fi
}
mean2() { awk -v a="${1:-0}" -v b="${2:-0}" 'BEGIN{printf "%.3f", (a+b)/2}'; }
banner "GPU: two warm-up runs (not read), then the N=21 cells Y N N Y   (Y = 463's kernel, N = the default)"
run_cell W21a 21 Y; run_cell W21b 21 Y
for x in "21_Y1 Y" "21_N1 N" "21_N2 N" "21_Y2 Y"; do set -- $x; run_cell "$1" 21 "$2"; done
[[ "$HARDFAIL" -gt 0 ]] && summary_exit
Y21="$(mean2 "${CMS[21_Y1]}" "${CMS[21_Y2]}")"; N21="$(mean2 "${CMS[21_N1]}" "${CMS[21_N2]}")"; R21="$(ratio "$N21" "$Y21")"
info "N21" "Y $Y21 ms (the two: ${CMS[21_Y1]}, ${CMS[21_Y2]}; second / first $(ratio "${CMS[21_Y2]}" "${CMS[21_Y1]}"); the warm-ups ${CMS[W21a]}, ${CMS[W21b]})"
info "N21" "N $N21 ms (the two: ${CMS[21_N1]}, ${CMS[21_N2]}; second / first $(ratio "${CMS[21_N2]}" "${CMS[21_N1]}"))"
info "N21_N_over_Y" "$R21   (the same trips, the same instructions in a trip)"
if band "$R21" 0.997 1.003; then pass "P_N21_cells_in_band ($R21, registered 0.997 .. 1.003)"; else info "P_N21_cells_outside_statement" "$R21 (registered 0.997 .. 1.003)"; fi

banner "GPU: ./$PY_BIN -g 21 $G_LAST   (the .py's path, the default build)"
CL="${REV}_crunner_logs"; [[ -d "$CL" ]] && mv "$CL" "${CL}.before_${TS}"
touch "$LOGDIR/.g_start"
env -u NQ_REC_OUT -u NQ_MAX_BLOCKS -u NQ_BLOCK -u NQ_LOGIC "./$PY_BIN" -g 21 "$G_LAST" > "$LOGDIR/g_stdout.log" 2>&1; G_RC=$?
kill "$CLK_PID" 2>/dev/null; wait "$CLK_PID" 2>/dev/null || true; CLK_PID=""
cp -rp "$CL" "$LOGDIR/" 2>/dev/null || true
grep -E '^ *2[0-9]:' "$LOGDIR/g_stdout.log" | sed 's/^/      /'
declare -A GR=()
for n in 21 22 23; do
  [[ "$n" -le "$G_LAST" ]] || continue
  lg="$CL/crunner_${CU_BIN}_N${n}.log"; kms="$(field "$lg" kernel_ms)"; tot="$(field "$lg" total_sum)"
  out="$(ls -t "/tmp/crunner_N${n}_results_reordered.bin" "/tmp/crunner_N${n}_results.bin" 2>/dev/null | head -1)"; sha="-"
  [[ -n "$out" && "$out" -nt "$LOGDIR/.g_start" ]] && sha="$(sha256sum "$out" | cut -c1-16)"
  read -r c_sm c_pw c_tc c_n c_hist <<< "$(clk_stat "$LOGDIR/clk.tsv" "$(stat -c %Y "$lg" 2>/dev/null || echo 0)" "${kms:-0}")"
  if [[ "$G_RC" == "0" && -n "$kms" && "$tot" == "${ORACLE[$n]}" && "${sha:0:8}" == "${BINSHA[$n]}" ]] && grep -q '\[gpu-run-correctness\] MATCH' "$lg" && grep -q "\[gpu-logic\].*${SW_CELL[N]}" "$lg" && grep -q 'local_bytes_per_thread=96 ' "$lg"; then
    GR[$n]="$(ratio "$kms" "${PROD[$n]}")"
    pass "G$n [-g] kernel_ms=$kms ($(hms "$kms")) total_sum=$tot MATCH, production's results.bin = ${GR[$n]} x 463's ${PROD[$n]} (SM $c_sm MHz: $c_hist; $c_pw W, $c_tc C)"
    if band "${GR[$n]}" "${G_LO[$n]}" "${G_HI[$n]}"; then pass "P_G${n}_in_band (${GR[$n]}, registered ${G_LO[$n]} .. ${G_HI[$n]})"; else info "P_G${n}_outside_statement" "${GR[$n]} (registered ${G_LO[$n]} .. ${G_HI[$n]})"; fi
  else fail "G$n" "rc=$G_RC total_sum=${tot:-?} kernel_ms=${kms:-?} results sha $sha (production's ${BINSHA[$n]}), or the log lacks MATCH / the switches / 96 B ($lg)"; fi
done

banner "Verdict   (line: N=21 and N=22 <= $SLOW x 463's, N=23 <= $LINE23 x 463's)"
info "against_463" "N=21 ${GR[21]:-?}   N=22 ${GR[22]:-not run}   N=23 ${GR[23]:-not run}   (the N=21 cells: N / Y = $R21; the trips counted: N=23 0.9947, N=24 0.9888, N=25 0.9764)"
if [[ "$HARDFAIL" -eq 0 && -n "${GR[21]:-}" && -n "${GR[22]:-}" && -n "${GR[23]:-}" ]] && le "${GR[21]}" "$SLOW" && le "${GR[22]}" "$SLOW" && le "${GR[23]}" "$LINE23"; then info "RULE_MET" "production = 466 (the centre of the tie order by the record's rows)"
elif [[ -z "${GR[23]:-}" ]]; then info "RULE_NOT_JUDGED" "N=23 has no reading"
else info "RULE_NOT_MET" "production stays 463"; fi
summary_exit
