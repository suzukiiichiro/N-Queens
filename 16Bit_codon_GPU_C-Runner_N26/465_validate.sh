#!/usr/bin/env bash
# 465_validate.sh -- TRIAL, counted off the machine: QMRV_KP 5 (463's order -- the SAME tree, trip for trip -- with the row's pos carried in the
#   key: the table is 16 bits an entry, (slot << 5) | pos, and the verdict takes the best row from the key instead of reading rw[]) against
#   463's kernel, in cells at N=21 and N=22. The DEFAULT build is 463's kernel; production does not change in 465.
#   ORDER: static -> nvcc default (S9: == 463's kernel) -> nvcc P = -DQMRV_KP=5 -DQMRV_ONE=0 (S10: == the SASS counted beforehand, 96 B) ->
#   nvcc Q = -DQMRV_KP=4 -DQMRV_ONE=0 (a control: the 8-bit table, one instruction more a row) -> codon -> Y2 (CPU: P and Q == the default
#   a record AND in every counter, the first Y2_RECORDS of N=21) -> RS (rowscan N=21, N=22: the highest pos fits P's table) -> T (P == the
#   default a record and in every counter on a sample of N=21 .. 25, where the input is here) -> two warm-up runs (not read) -> the cells
#   N=21: D P Q Q P D, N=22: D P P D (D = the default; each binary run directly at 64 x 1120) -> ./465Py_kernel_maxd16_final -g 21 21.
#   HARD: the search texts, S9, S10 (and P's 96 B), Y2 and T (a record's result and the counters; N=21 must be there), RS; every cell: rc,
#       the oracle, MATCH, production's results.bin, its QMRV_KP in the [gpu-logic] line; -g 21 21: rc, the oracle, MATCH, production's
#       results.bin.
#   REGISTERED: P / D at N=21 and at N=22 0.965 .. 1.005 (0.968 if all of what 464's K gained a trip was the verdict's read of rw, 1.00 if
#       none of it was). Q / P at N=21 0.995 .. 1.030 (7 instructions more a trip, beside the chain). Outside: INFO.
#   LINE (set before the run): all HARD, and P / D <= 0.985 at N=21 AND at N=22 -> 466 makes QMRV_KP 5 the default and runs -g 21 23.
#
# Run:  bash 465_validate.sh 2>&1 | tee 465_validate_stdout.log     (about 25 minutes: builds and CPU 5, the warm-ups and the N=21 cells
#       3, the N=22 cells 13, -g 21 21 1.  GPU=0 stops before the GPU.  N22=0 leaves the N=22 cells out: the line is then not judged.)
set -u
REV=465
CU_SRC="${REV}_kernel_maxd16.cu"; PY_SRC="${REV}Py_kernel_maxd16_final.py"; CU_BIN="${REV}_kernel_maxd16"; PY_BIN="${REV}Py_kernel_maxd16_final"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"; CUOBJDUMP="${CUOBJDUMP:-/usr/local/cuda/bin/cuobjdump}"; CODON="${CODON:-codon}"; ARCH="${ARCH:-sm_86}"
GPU="${GPU:-1}"; SASS_CHECK="${SASS_CHECK:-1}"; Y2="${Y2:-1}"; Y2_RECORDS="${Y2_RECORDS:-2000}"; CLK_INTERVAL="${CLK_INTERVAL:-2}"; CPU_TIMEOUT="${CPU_TIMEOUT:-40m}"
N22="${N22:-1}"; LINE="${LINE:-0.985}"; PKN="${PKN:-28}"
P_FLAGS="-DQMRV_KP=5 -DQMRV_ONE=0"                                                  # the candidate: 463's order, the pos in the key, a 16-bit table
Q_FLAGS="-DQMRV_KP=4 -DQMRV_ONE=0"                                                  # a control: the same with the 8-bit table (one instruction more a row)
QMRV_SHA_D=93c65337e78ea439; QMRV_REAL_D=588; PP_SHA_D=120ba40d256111dc          # 463's kernel (the text is 464's default)
QMRV_SHA_P=d021da8702f66bc5; QMRV_REAL_P=588; PP_SHA_P=291f37b5462ecbb0          # counted with nvcc 13.0.88 off the machine
QMRV_SHA_Q=c7bb7f429ab57083; QMRV_REAL_Q=601; PP_SHA_Q=4d8572daa2620b99
SW_463="qmrv_vn=1 qmrv_hq=1 qmrv_pz=2 qmrv_pv=1"
declare -A SW_CELL=([D]="$SW_463 qmrv_one=1 qmrv_mk=2 qmrv_kp=0" [P]="$SW_463 qmrv_one=0 qmrv_mk=2 qmrv_kp=5" [Q]="$SW_463 qmrv_one=0 qmrv_mk=2 qmrv_kp=4")
declare -A IN=([21]="constellations_N21_6.bin.soa_ref_361.bin.maxd14only_363.bin.sched394f.bin" [22]="constellations_N22_7.bin.soa_ref_361.bin.maxd14only_363.bin.sched394f.bin" [23]="constellations_N23_7.bin.soa_ref_361.bin.maxd16only_413.bin.sched394f.bin" [24]="constellations_N24_7.bin.soa_ref_361.bin.d16only_415.bin.sched394f.bin" [25]="constellations_N25_7.bin.soa_ref_361.bin.d17only_417.bin.sched394f.bin")
declare -A ORACLE=([21]=314666222712 [22]=2691008701644)
declare -A PROD=([21]=22261.240 [22]=188578.906)                                  # 463's
declare -A BINSHA=([21]="${SHA21:-aaee8e89}" [22]="${SHA22:-756cffdf}")
declare -A REG_LO=([21]=0.965 [22]=0.965); declare -A REG_HI=([21]=1.005 [22]=1.005)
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
    sudo -n chown -R "$(id -u):$(id -g)" "$LOGDIR" 2>/dev/null || true
    rm -rf "$LOGDIR/bins" 2>/dev/null; rm -f "${CU_BIN}"_cell_[PQ] 2>/dev/null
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

banner "465: static   (line, set before the run: P / D <= $LINE at N=21 and at N=22)"
for f in "$CU_SRC" "$PY_SRC"; do [[ -s "$f" ]] && pass "file_present[$f]" || { fail "file_present[$f]" "missing"; summary_exit; }; done
declare -A INP
INP[21]="$(locate "${IN[21]}")"
[[ -n "${INP[21]}" ]] && pass "input_located[N=21] ${INP[21]}" || { fail "input_located[N=21]" "${IN[21]} not found"; summary_exit; }
INP[22]="$(locate "${IN[22]}")"; [[ -n "${INP[22]}" ]] && pass "input_located[N=22] ${INP[22]}" || info "input_located[N=22]" "${IN[22]} not found: no N=22 cells, the line is not judged"
grep -q '^REV_TAG:str="465"' "$PY_SRC" && pass "source_rev_tag_is_465" || fail "source_rev_tag_is_465" "REV_TAG is not 465"
grep -q 'CRunnerEntry(17,"./465_kernel_maxd16","NQ_BLOCK=64 NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 "' "$PY_SRC" && pass "source_table_entry_465_binary" || fail "source_table_entry_465_binary" "the maxd17 entry does not name ./465_kernel_maxd16"
grep -q '^A10G_FINAL_DEFAULT_MAX_BLOCKS:int=1120 ' "$PY_SRC" && pass "py_default_shape_is_1120" || fail "py_default_shape_is_1120" "A10G_FINAL_DEFAULT_MAX_BLOCKS is not 1120"
awk '/^import gpu$/{exit} {print}' "$PY_SRC" | grep -q '465' && pass "py_revision_note_present (465 is named in the docstrings)" || fail "py_revision_note_present" "the text before 'import gpu' does not name 465"
grep -q 'rev465' "$CU_SRC" && pass "cu_header_note_present" || fail "cu_header_note_present" "no rev465 note"
ppsha() { gcc -E -P -x c "$@" "$CU_SRC" 2>/dev/null | awk '/^static uint64_t process_queue_mrv\(/{f=1} f{print} f&&/^}/{exit}' | sha256sum | cut -c1-16; }
PB="$(ppsha)"; PP="$(ppsha $P_FLAGS)"; PQ="$(ppsha $Q_FLAGS)"
[[ "$PB" == "$PP_SHA_D" ]] && pass "cu_default_search_text_is_what_was_counted (sha $PB)" || { fail "cu_default_search_text" "sha $PB, the text that was counted is $PP_SHA_D"; summary_exit; }
[[ "$PP" == "$PP_SHA_P" ]] && pass "cu_P_search_text_is_what_was_counted (sha $PP)" || { fail "cu_P_search_text" "sha $PP, the text that was counted is $PP_SHA_P"; summary_exit; }
[[ "$PQ" == "$PP_SHA_Q" ]] && pass "cu_Q_search_text_is_what_was_counted (sha $PQ)" || info "cu_Q_search_text" "sha $PQ, the text that was counted is $PP_SHA_Q (the control)"
ok=1; for sw in "KP 0" "HQ 1" "PZ 2" "VN 1" "PV 1" "ONE 1" "MK 2"; do grep -q "^#define QMRV_${sw} " "$CU_SRC" || { ok=0; fail "cu_default_QMRV_${sw// /_}" "no '#define QMRV_${sw} '"; }; done
[[ "$ok" == "1" ]] && pass "cu_switches_default (KP 0; 463's HQ 1, PZ 2, VN 1, PV 1, ONE 1, MK 2)"
[[ "$HARDFAIL" -gt 0 ]] && summary_exit
mkdir -p "$LOGDIR/sass" "$LOGDIR/bins"; pass "logdir_created[$LOGDIR]"
{ echo "=== $REV env (pre) $(date -Is) ==="; nvidia-smi 2>&1; "$NVCC" --version 2>&1; gcc --version 2>&1 | head -1; for n in 21 22 23 24 25; do f="$(locate "${IN[$n]}")"; [[ -n "$f" ]] && ls -lL "$f"; done; } > "$LOGDIR/00_env_pre.txt" 2>&1

banner "Building"
frame_of() { grep -A2 'Function properties for _Z15kernel_qmrv_gpu' "$1" | tr '\n' ' ' | grep -o '[0-9]* bytes stack frame, [0-9]* bytes spill stores.*Used [0-9]* registers' | sed 's/, [0-9]* bytes spill loads ptxas info *: /, /'; }
declare -A CELL_BIN=([D]="$CU_BIN" [P]="${CU_BIN}_cell_P" [Q]="${CU_BIN}_cell_Q"); declare -A CELL_FLAGS=([D]="" [P]="$P_FLAGS" [Q]="$Q_FLAGS")
declare -A C_SHA=(); declare -A C_REAL=(); declare -A C_OPS=()
for c in D P Q; do
  cb="${CELL_BIN[$c]}"; rm -f "$cb"; "$NVCC" -O3 -arch="$ARCH" -lineinfo -Xptxas -v ${CELL_FLAGS[$c]} -o "$cb" "$CU_SRC" -lcuda > "$LOGDIR/05_nvcc_${REV}_${c}.log" 2>&1
  [[ -x "$cb" ]] && pass "nvcc_build[$cb]" || { fail "nvcc_build[$cb]" "$(grep -i error "$LOGDIR/05_nvcc_${REV}_${c}.log" | head -3)"; summary_exit; }
  "$CUOBJDUMP" -sass "./$cb" > "$LOGDIR/sass/${cb}.txt" 2>&1
  read -r s_sha s_real <<< "$(sass_stat "$LOGDIR/sass/${cb}.txt" kernel_qmrv_gpu)"; C_SHA[$c]="$s_sha"; C_REAL[$c]="$s_real"; C_OPS[$c]="$(sass_ops "$LOGDIR/sass/${cb}.txt" kernel_qmrv_gpu)"
done
FR="$(frame_of "$LOGDIR/05_nvcc_${REV}_D.log")"; FRP="$(frame_of "$LOGDIR/05_nvcc_${REV}_P.log")"
if [[ "$SASS_CHECK" != "1" ]]; then info "S9 / S10" "not checked (SASS_CHECK=$SASS_CHECK): D ${C_SHA[D]} ${C_REAL[D]}, P ${C_SHA[P]} ${C_REAL[P]}"
else
  if [[ "${C_SHA[D]}" == "$QMRV_SHA_D" && "${C_REAL[D]}" == "$QMRV_REAL_D" ]]; then pass "S9_default_build_is_463s_kernel (sha ${C_SHA[D]}, real ${C_REAL[D]}; $FR)"
  else fail "S9_default_build_differs_from_463" "sha ${C_SHA[D]} real ${C_REAL[D]}, 463 is $QMRV_SHA_D / $QMRV_REAL_D ($FR)"; summary_exit; fi
  if [[ "${C_SHA[P]}" == "$QMRV_SHA_P" && "${C_REAL[P]}" == "$QMRV_REAL_P" ]]; then pass "S10_P_qmrv_sass_is_what_was_counted (sha ${C_SHA[P]}, real ${C_REAL[P]}; $FRP)"
  else fail "S10_P_qmrv_sass_differs_from_what_was_counted" "sha ${C_SHA[P]} real ${C_REAL[P]}, counted $QMRV_SHA_P / $QMRV_REAL_P ($FRP)"; summary_exit; fi
  if [[ "${C_SHA[Q]}" == "$QMRV_SHA_Q" ]]; then pass "Q_build (sha ${C_SHA[Q]}, real ${C_REAL[Q]}: what was counted)"; else info "Q_build" "sha ${C_SHA[Q]} real ${C_REAL[Q]}; counted $QMRV_SHA_Q / $QMRV_REAL_Q"; fi
fi
[[ "$FRP" == 96\ bytes\ stack\ frame* ]] && pass "P_block_is_96_bytes ($FRP)" || { fail "P_block_is_not_96_bytes" "'$FRP' (the 16-bit table and the frames must fit the 96 B of 463)"; summary_exit; }
info "ops" "P against the default (463's kernel): $(ops_delta "${C_OPS[D]}" "${C_OPS[P]}")"
info "ops" "Q against P: $(ops_delta "${C_OPS[P]}" "${C_OPS[Q]}")"
if [[ -s rev386_validation_helpers.py ]]; then rm -f "$PY_BIN"; "$CODON" build -release "$PY_SRC" > "$LOGDIR/06_codon_${REV}.log" 2>&1
  [[ -x "$PY_BIN" ]] && pass "CB_codon_build[$PY_BIN]" || { fail "CB_codon_build" "$(tail -2 "$LOGDIR/06_codon_${REV}.log")"; summary_exit; }
elif [[ "$GPU" == "1" ]]; then fail "CB_codon_build" "rev386_validation_helpers.py is not in this directory"; summary_exit
else info "CB_codon_build" "skipped (rev386_validation_helpers.py not here; GPU=0)"; fi

banner "Y2 / RS / T (CPU): P (and Q) against the default (463's kernel) -- a record's result AND every counter must be the same (the same tree)"
trips_of() { grep -o 'trips=[0-9]*' "$1" 2>/dev/null | head -1 | cut -d= -f2; }
stats_of() { grep -m1 '^\[qmrv-stats\]' "$1" 2>/dev/null; }
same_run() { [[ -s "$1" ]] && cmp -s "$1" "$2" && [[ -n "$(stats_of "$3")" && "$(stats_of "$3")" == "$(stats_of "$4")" ]]; }     # <out a> <out b> <log a> <log b>
if [[ "$Y2" == "1" ]]; then
  gcc -O2 -x c -DQMRV_STATS -o "$LOGDIR/bins/cpu_sd" "$CU_SRC" -lm > "$LOGDIR/07_gcc.log" 2>&1; gcc -O2 -x c -DQMRV_STATS $P_FLAGS -o "$LOGDIR/bins/cpu_sp" "$CU_SRC" -lm >> "$LOGDIR/07_gcc.log" 2>&1
  gcc -O2 -x c -DQMRV_STATS $Q_FLAGS -o "$LOGDIR/bins/cpu_sq" "$CU_SRC" -lm >> "$LOGDIR/07_gcc.log" 2>&1
  [[ -x "$LOGDIR/bins/cpu_sd" && -x "$LOGDIR/bins/cpu_sp" && -x "$LOGDIR/bins/cpu_sq" ]] || { fail "gcc_build" "$(grep -m2 error "$LOGDIR/07_gcc.log")"; summary_exit; }
  T0=$(date +%s)
  ( NQ_LOGIC=qmrv "$LOGDIR/bins/cpu_sd" 21 "${INP[21]}" "$LOGDIR/bins/y_d.bin" "$Y2_RECORDS" > "$LOGDIR/y2_d.log" 2>&1 ) &
  ( NQ_LOGIC=qmrv "$LOGDIR/bins/cpu_sp" 21 "${INP[21]}" "$LOGDIR/bins/y_p.bin" "$Y2_RECORDS" > "$LOGDIR/y2_p.log" 2>&1 ) &
  ( NQ_LOGIC=qmrv "$LOGDIR/bins/cpu_sq" 21 "${INP[21]}" "$LOGDIR/bins/y_q.bin" "$Y2_RECORDS" > "$LOGDIR/y2_q.log" 2>&1 ) &
  wait
  td="$(trips_of "$LOGDIR/y2_d.log")"
  if same_run "$LOGDIR/bins/y_d.bin" "$LOGDIR/bins/y_p.bin" "$LOGDIR/y2_d.log" "$LOGDIR/y2_p.log" && grep -q "qmrv_kp=0" "$LOGDIR/y2_d.log" && grep -q "qmrv_kp=5" "$LOGDIR/y2_p.log"; then
    pass "Y2_cpu_P_equals_default_per_record_and_in_every_counter (first $Y2_RECORDS records of N=21, total_sum=$(field "$LOGDIR/y2_d.log" total_sum), trips $td; $(( $(date +%s) - T0 )) s)"
    [[ "$td" == "408726258" ]] && pass "Y2_default_trips_are_463s (408726258)" || info "Y2_default_trips" "$td (463's validation had 408726258 on the first 2000 records)"
  else fail "Y2_cpu_P_vs_default" "the per-record outputs or the counters differ, a run did not finish, or a logic line lacks its qmrv_kp. $(grep -m1 'QMRV-' "$LOGDIR/y2_p.log" | cut -c1-120) ($LOGDIR/y2_*.log)"; summary_exit; fi
  if same_run "$LOGDIR/bins/y_d.bin" "$LOGDIR/bins/y_q.bin" "$LOGDIR/y2_d.log" "$LOGDIR/y2_q.log" && grep -q "qmrv_kp=4" "$LOGDIR/y2_q.log"; then
    pass "Y2_cpu_Q_equals_default_per_record_and_in_every_counter (the same $Y2_RECORDS records)"
  else fail "Y2_cpu_Q_vs_default" "the per-record outputs or the counters differ, or the run did not finish. $(grep -m1 'QMRV-' "$LOGDIR/y2_q.log" | cut -c1-120) ($LOGDIR/y2_q.log)"; summary_exit; fi
  gcc -O2 -x c -o "$LOGDIR/bins/cpu_d" "$CU_SRC" -lm >> "$LOGDIR/07_gcc.log" 2>&1
  for n in 21 22; do
    [[ -n "${INP[$n]:-}" ]] || continue
    NQ_LOGIC=rowscan "$LOGDIR/bins/cpu_d" "$n" "${INP[$n]}" /dev/null > "$LOGDIR/rowscan_N$n.log" 2>&1
    mp="$(grep -o 'max_pos=[0-9]*' "$LOGDIR/rowscan_N$n.log" | head -1 | cut -d= -f2)"
    if grep -q 'table_ne_masks=0 verdict=OK' "$LOGDIR/rowscan_N$n.log" && [[ -n "$mp" && "$mp" -lt "$PKN" ]]; then
      pass "RS_rowscan_N$n ($(grep -o 'records=[0-9]*' "$LOGDIR/rowscan_N$n.log" | head -1), $(grep -o 'max_rows=[0-9]* max_pos=[0-9]*' "$LOGDIR/rowscan_N$n.log" | head -1), table_ne_masks=0; the highest pos is under P's $PKN entries)"
    else fail "RS_rowscan_N$n" "max_pos=${mp:-?} (P's table has $PKN entries) or: $(tail -1 "$LOGDIR/rowscan_N$n.log" | cut -c1-160)"; summary_exit; fi
  done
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
    ( NQ_LOGIC=qmrv timeout "$CPU_TIMEOUT" "$LOGDIR/bins/cpu_sd" "$n" "$LOGDIR/bins/slice_N$n.bin" "$LOGDIR/bins/s${n}_d.bin" > "$LOGDIR/cpu_N${n}_d.log" 2>&1 ) &
    ( NQ_LOGIC=qmrv timeout "$CPU_TIMEOUT" "$LOGDIR/bins/cpu_sp" "$n" "$LOGDIR/bins/slice_N$n.bin" "$LOGDIR/bins/s${n}_p.bin" > "$LOGDIR/cpu_N${n}_p.log" 2>&1 ) &
  done
  wait
  for n in 21 22 23 24 25; do
    [[ -n "${INP[$n]:-}" ]] || continue
    recs=$(( $(wc -c < "$LOGDIR/bins/slice_N$n.bin" 2>/dev/null || echo 0) / 28 ))
    td="$(trips_of "$LOGDIR/cpu_N${n}_d.log")"; tp="$(trips_of "$LOGDIR/cpu_N${n}_p.log")"
    if [[ "$recs" -eq 0 ]]; then info "T[N=$n]" "the sample is empty: no reading"
    elif [[ -z "$td" || -z "$tp" ]]; then
      if grep -q 'MRV-\|OVERFLOW' "$LOGDIR/cpu_N${n}_p.log" "$LOGDIR/cpu_N${n}_d.log"; then fail "T[N=$n]_stopped" "$(grep -h -m1 'MRV-\|OVERFLOW' "$LOGDIR/cpu_N${n}_p.log" "$LOGDIR/cpu_N${n}_d.log" | head -1 | cut -c1-160)"
      elif [[ "$n" == "21" ]]; then fail "T[N=21]_no_reading" "not finished within $CPU_TIMEOUT"
      else info "T[N=$n]" "not finished within $CPU_TIMEOUT ($recs records): no reading"; fi
    elif same_run "$LOGDIR/bins/s${n}_d.bin" "$LOGDIR/bins/s${n}_p.bin" "$LOGDIR/cpu_N${n}_d.log" "$LOGDIR/cpu_N${n}_p.log"; then
      pass "T[N=$n] P == default per record and in every counter ($recs records, every ${EVERY[$n]}-th, total_sum=$(field "$LOGDIR/cpu_N${n}_d.log" total_sum), trips $td, $(grep -o 'maxsp=[0-9]*' "$LOGDIR/cpu_N${n}_d.log" | head -1))"
    else fail "T[N=$n]_P_vs_default" "the per-record outputs or the counters differ (trips $tp / $td; $LOGDIR/cpu_N${n}_*.log)"; fi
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
# run_cell <name> <N> <D|P|Q>: the binary run directly; CMS[name] is set when every check holds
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
banner "GPU: two warm-up runs (not read), then the N=21 cells D P Q Q P D   (D = the default = 463's kernel)"
run_cell W21a 21 D; run_cell W21b 21 D
for x in "21_D1 D" "21_P1 P" "21_Q1 Q" "21_Q2 Q" "21_P2 P" "21_D2 D"; do set -- $x; run_cell "$1" 21 "$2"; done
[[ "$HARDFAIL" -gt 0 ]] && summary_exit
D21="$(mean2 "${CMS[21_D1]}" "${CMS[21_D2]}")"; P21="$(mean2 "${CMS[21_P1]}" "${CMS[21_P2]}")"; Q21="$(mean2 "${CMS[21_Q1]}" "${CMS[21_Q2]}")"; R21="$(ratio "$P21" "$D21")"; RQD="$(ratio "$Q21" "$D21")"; RQP="$(ratio "$Q21" "$P21")"
info "N21" "D $D21 ms (the two: ${CMS[21_D1]}, ${CMS[21_D2]}; second / first $(ratio "${CMS[21_D2]}" "${CMS[21_D1]}"); the warm-ups ${CMS[W21a]}, ${CMS[W21b]}; 463's -g value ${PROD[21]})"
info "N21" "P $P21 ms (the two: ${CMS[21_P1]}, ${CMS[21_P2]}; second / first $(ratio "${CMS[21_P2]}" "${CMS[21_P1]}"))"
info "N21" "Q $Q21 ms (the two: ${CMS[21_Q1]}, ${CMS[21_Q2]}; second / first $(ratio "${CMS[21_Q2]}" "${CMS[21_Q1]}"))"
info "N21_P_over_D" "$R21"
info "N21_Q_over_D" "$RQD"
if band "$R21" "${REG_LO[21]}" "${REG_HI[21]}"; then pass "P_N21_P_in_band ($R21, registered ${REG_LO[21]} .. ${REG_HI[21]})"; else info "P_N21_P_outside_statement" "$R21 (registered ${REG_LO[21]} .. ${REG_HI[21]})"; fi
if band "$RQP" 0.995 1.030; then pass "P_N21_Q_over_P_in_band ($RQP, registered 0.995 .. 1.030)"; else info "P_N21_Q_over_P_outside_statement" "$RQP (registered 0.995 .. 1.030)"; fi
R22=""
if [[ "$N22" == "1" && -n "${INP[22]}" ]]; then
  banner "GPU: the N=22 cells D P P D"
  for x in "22_D1 D" "22_P1 P" "22_P2 P" "22_D2 D"; do set -- $x; run_cell "$1" 22 "$2"; done
  [[ "$HARDFAIL" -gt 0 ]] && summary_exit
  D22="$(mean2 "${CMS[22_D1]}" "${CMS[22_D2]}")"; P22="$(mean2 "${CMS[22_P1]}" "${CMS[22_P2]}")"; R22="$(ratio "$P22" "$D22")"
  info "N22" "D $D22 ms (the two: ${CMS[22_D1]}, ${CMS[22_D2]}; second / first $(ratio "${CMS[22_D2]}" "${CMS[22_D1]}"); 463's -g value ${PROD[22]})"
  info "N22" "P $P22 ms (the two: ${CMS[22_P1]}, ${CMS[22_P2]}; second / first $(ratio "${CMS[22_P2]}" "${CMS[22_P1]}"))"
  info "N22_P_over_D" "$R22"
  if band "$R22" "${REG_LO[22]}" "${REG_HI[22]}"; then pass "P_N22_P_in_band ($R22, registered ${REG_LO[22]} .. ${REG_HI[22]})"; else info "P_N22_P_outside_statement" "$R22 (registered ${REG_LO[22]} .. ${REG_HI[22]})"; fi
else info "N22" "no N=22 cells (N22=$N22, input '${INP[22]}')"; fi

banner "GPU: ./$PY_BIN -g 21 21   (the .py's path; the default build, so 463's speed)"
CL="${REV}_crunner_logs"; [[ -d "$CL" ]] && mv "$CL" "${CL}.before_${TS}"
touch "$LOGDIR/.g_start"
env -u NQ_REC_OUT -u NQ_MAX_BLOCKS -u NQ_BLOCK -u NQ_LOGIC "./$PY_BIN" -g 21 21 > "$LOGDIR/g_stdout.log" 2>&1; G_RC=$?
kill "$CLK_PID" 2>/dev/null; wait "$CLK_PID" 2>/dev/null || true; CLK_PID=""
cp -rp "$CL" "$LOGDIR/" 2>/dev/null || true
grep -E '^ *2[0-9]:' "$LOGDIR/g_stdout.log" | sed 's/^/      /'
lg="$CL/crunner_${CU_BIN}_N21.log"; kms="$(field "$lg" kernel_ms)"; tot="$(field "$lg" total_sum)"
out="$(ls -t /tmp/crunner_N21_results_reordered.bin /tmp/crunner_N21_results.bin 2>/dev/null | head -1)"; sha="-"
[[ -n "$out" && "$out" -nt "$LOGDIR/.g_start" ]] && sha="$(sha256sum "$out" | cut -c1-16)"
if [[ "$G_RC" == "0" && -n "$kms" && "$tot" == "${ORACLE[21]}" && "${sha:0:8}" == "${BINSHA[21]}" ]] && grep -q '\[gpu-run-correctness\] MATCH' "$lg" && grep -q "\[gpu-logic\].*${SW_CELL[D]}" "$lg" && grep -q 'local_bytes_per_thread=96 ' "$lg"; then
  pass "G21 [-g 21 21, the default build] kernel_ms=$kms total_sum=$tot MATCH, production's results.bin = $(ratio "$kms" "${PROD[21]}") x 463's ${PROD[21]}"
else fail "G21" "rc=$G_RC total_sum=${tot:-?} kernel_ms=${kms:-?} results sha $sha (production's ${BINSHA[21]}), or the log lacks MATCH / the switches / 96 B ($lg)"; fi

banner "Verdict   (line: P / D <= $LINE at N=21 and at N=22)"
info "P_over_D" "N=21 $R21   N=22 ${R22:-not measured}   (Q / D at N=21 $RQD, Q / P $RQP; 464's K / D was 1.0101 and 1.0009, a trip of K 0.968 x 463's)"
if [[ "$HARDFAIL" -eq 0 && -n "$R22" ]] && le "$R21" "$LINE" && le "$R22" "$LINE"; then info "RULE_MET" "QMRV_KP 5 is faster than 463 by the line at both N: 466 makes it the default and runs -g 21 23"
elif [[ -z "$R22" ]]; then info "RULE_NOT_JUDGED" "N=22 was not measured"
else info "RULE_NOT_MET" "QMRV_KP 5 is not adopted on these numbers; production stays 463"; fi
summary_exit
