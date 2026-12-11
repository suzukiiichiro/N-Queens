#!/usr/bin/env bash
# 462_validate.sh -- PRODUCTION SWITCH, counted off the machine: QMRV_T2R 3, QMRV_SPP 1, QMRV_RZ 1 are the default build: 461's search
#   node for node and trip for trip, 612 instructions for 634. The .py's -g path runs ./462_kernel_maxd16.
#   ORDER: static -> nvcc default (S9: == the SASS counted beforehand) -> nvcc Y (S10: the three at 0 == 461's kernel) -> codon ->
#   Y2 (CPU: the default == Y a record and in every counter, the first Y2_RECORDS of N=21) -> RS (rowscan N=21) -> T (the same
#   comparison on a sample of N=21 .. 25, where the input is here) -> ./462Py_kernel_maxd16_final -g 21 23 -> the verdict.
#   HARD: the search texts, S9, S10, Y2, RS, T (N=21; a difference at any N); -g: rc, each N the oracle, MATCH, 64 x 1120, the
#       switches in the [gpu-logic] line, 96 B, production's results.bin.
#   REGISTERED (x 461's 25,167.479 / 214,885.203 / 1,853,918.125 ms): N=21 0.940 .. 0.970; N=22 0.940 .. 0.972; N=23 0.940 .. 0.972.
#       Outside: INFO. And: N=23 goes UNDER 30 minutes (1,800,000 ms; it needs 0.9709 x).
#   ADOPTION (lines set before the run): all HARD, and N=21, N=22, N=23 each <= 0.985 x 461's -> 462 is production.
#
# Run:  bash 462_validate.sh 2>&1 | tee 462_validate_stdout.log     (about 38 minutes: builds and CPU 3, -g 21 23 about 35.
#       GPU=0 stops before the run.  NMIN / NMAX change the range of -g.)
set -u
REV=462
CU_SRC="${REV}_kernel_maxd16.cu"; PY_SRC="${REV}Py_kernel_maxd16_final.py"; CU_BIN="${REV}_kernel_maxd16"; PY_BIN="${REV}Py_kernel_maxd16_final"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"; CUOBJDUMP="${CUOBJDUMP:-/usr/local/cuda/bin/cuobjdump}"; CODON="${CODON:-codon}"; ARCH="${ARCH:-sm_86}"
GPU="${GPU:-1}"; SASS_CHECK="${SASS_CHECK:-1}"; Y2="${Y2:-1}"; Y2_RECORDS="${Y2_RECORDS:-2000}"; CLK_INTERVAL="${CLK_INTERVAL:-2}"; CPU_TIMEOUT="${CPU_TIMEOUT:-40m}"
NMIN="${NMIN:-21}"; NMAX="${NMAX:-23}"; GROSS="${GROSS:-1.02}"
Y_FLAGS="-DQMRV_T2R=0 -DQMRV_SPP=0 -DQMRV_RZ=0"                                   # 461's kernel
Z_FLAGS="$Y_FLAGS -DQMRV_SLM=0 -DQMRV_DX=0 -DQMRV_OT=0 -DQMRV_RB1=0 -DQMRV_T2S=0 -DQMRV_POP2M=0"; P_FLAGS="$Z_FLAGS -DQMRV_FSC=0"; OLD_FLAGS="-DQMRV_PB=0 -DQMRV_FSC=0"
QMRV_SHA_D=db93e5bf87b2891c; QMRV_REAL_D=612; PP_SHA_D=710dadba147a2911          # 462, counted with nvcc 13.0.88 off the machine
QMRV_SHA_Y=dfdfa6829d3b0b66; QMRV_REAL_Y=634; PP_SHA_Y=59b686b1cc0d0c26          # 461 (= 460's B)
PP_SHA_Z=55ce75fbe6ddadab                                                        # 457
PP_SHA_P=4986b76340ce5385; PP_SHA_452=480b4248e77204dc
SW_6="qmrv_slm=1 qmrv_dx=1 qmrv_ot=6 qmrv_rb1=1 qmrv_t2s=1 qmrv_pop2m=4"
SW_DEF="$SW_6 qmrv_t2r=3 qmrv_spp=1 qmrv_fb=0 qmrv_rz=1"; SW_Y="$SW_6 qmrv_t2r=0 qmrv_spp=0 qmrv_fb=0 qmrv_rz=0"
declare -A IN=([21]="constellations_N21_6.bin.soa_ref_361.bin.maxd14only_363.bin.sched394f.bin" [22]="constellations_N22_7.bin.soa_ref_361.bin.maxd14only_363.bin.sched394f.bin" [23]="constellations_N23_7.bin.soa_ref_361.bin.maxd16only_413.bin.sched394f.bin" [24]="constellations_N24_7.bin.soa_ref_361.bin.d16only_415.bin.sched394f.bin" [25]="constellations_N25_7.bin.soa_ref_361.bin.d17only_417.bin.sched394f.bin")
declare -A ORACLE=([21]=314666222712 [22]=2691008701644 [23]=24233937684440 [24]=227514171973736)
declare -A PROD=([21]=25167.479 [22]=214885.203 [23]=1853918.125 [24]=16873636)
declare -A BINSHA=([21]="${SHA21:-aaee8e89}" [22]="${SHA22:-756cffdf}" [23]="${SHA23:-b56eeda5}" [24]=ca1aecec)
declare -A LINE=([21]="${LINE21:-0.985}" [22]="${LINE22:-0.985}" [23]="${LINE23:-0.985}")
declare -A REG_LO=([21]=0.940 [22]=0.940 [23]=0.940); declare -A REG_HI=([21]=0.970 [22]=0.972 [23]=0.972)
declare -A EVERY=([21]=4000 [22]=60000 [23]=150000 [24]=400000 [25]=1500000)
PROD_CLK23=1706.6; PROD_PWR23=298.1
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

banner "462: static   (adoption lines, set before the run: N=21 <= ${LINE[21]} x, N=22 <= ${LINE[22]} x, N=23 <= ${LINE[23]} x 461's)"
for f in "$CU_SRC" "$PY_SRC"; do [[ -s "$f" ]] && pass "file_present[$f]" || { fail "file_present[$f]" "missing"; summary_exit; }; done
declare -A INP
INP[21]="$(locate "${IN[21]}")"
[[ -n "${INP[21]}" ]] && pass "input_located[N=21] ${INP[21]}" || { fail "input_located[N=21]" "${IN[21]} not found"; summary_exit; }
grep -q '^REV_TAG:str="462"' "$PY_SRC" && pass "source_rev_tag_is_462" || fail "source_rev_tag_is_462" "REV_TAG is not 462"
grep -q 'CRunnerEntry(17,"./462_kernel_maxd16","NQ_BLOCK=64 NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 "' "$PY_SRC" && pass "source_table_entry_462_binary" || fail "source_table_entry_462_binary" "the maxd17 entry does not name ./462_kernel_maxd16"
grep -q '^A10G_FINAL_DEFAULT_MAX_BLOCKS:int=1120 ' "$PY_SRC" && pass "py_default_shape_is_1120" || fail "py_default_shape_is_1120" "A10G_FINAL_DEFAULT_MAX_BLOCKS is not 1120"
# the note is looked for anywhere in the text before "import gpu" (the docstrings), whatever its heading or layout: Suzuki edits them.
awk '/^import gpu$/{exit} {print}' "$PY_SRC" | grep -q '462' && pass "py_revision_note_present (462 is named in the docstrings)" || fail "py_revision_note_present" "the text before 'import gpu' does not name 462"
grep -q 'rev462' "$CU_SRC" && pass "cu_header_note_present" || fail "cu_header_note_present" "no rev462 note"
ppsha() { gcc -E -P -x c "$@" "$CU_SRC" 2>/dev/null | awk '/^static uint64_t process_queue_mrv\(/{f=1} f{print} f&&/^}/{exit}' | sha256sum | cut -c1-16; }
PB="$(ppsha)"; PY="$(ppsha $Y_FLAGS)"; PZ="$(ppsha $Z_FLAGS)"; PP="$(ppsha $P_FLAGS)"; PO="$(ppsha $OLD_FLAGS)"
[[ "$PB" == "$PP_SHA_D" ]] && pass "cu_default_search_text_is_462s (sha $PB)" || { fail "cu_default_search_text_is_462s" "sha $PB, the text that was counted is $PP_SHA_D"; summary_exit; }
[[ "$PY" == "$PP_SHA_Y" ]] && pass "cu_Y_search_text_is_461s (sha $PY)" || { fail "cu_Y_search_text_is_461s" "sha $PY, 461 is $PP_SHA_Y"; summary_exit; }
[[ "$PZ" == "$PP_SHA_Z" ]] && pass "cu_Y_Z_search_text_is_457s (sha $PZ)" || { fail "cu_Y_Z_search_text_is_457s" "sha $PZ, 457 is $PP_SHA_Z"; summary_exit; }
[[ "$PP" == "$PP_SHA_P" ]] && pass "cu_Y_Z_FSC0_search_text_is_456s (sha $PP)" || { fail "cu_Y_Z_FSC0_search_text_is_456s" "sha $PP, 456 is $PP_SHA_P"; summary_exit; }
[[ "$PO" == "$PP_SHA_452" ]] && pass "cu_PB0_FSC0_search_text_is_452s (sha $PO)" || { fail "cu_PB0_FSC0_search_text_is_452s" "sha $PO, 452 is $PP_SHA_452"; summary_exit; }
grep -q '^#define QMRV_PB 1 ' "$CU_SRC" && grep -q '^#define QMRV_FSC 3 ' "$CU_SRC" && pass "cu_defaults_are_PB_1_FSC_3" || fail "cu_defaults_are_PB_1_FSC_3" "the default of QMRV_PB / QMRV_FSC"
ok=1; for sw in "SLM 1" "DX 1" "OT 6" "RB1 1" "T2S 1" "POP2M 4"; do grep -q "^#define QMRV_${sw} " "$CU_SRC" || { ok=0; fail "cu_default_QMRV_${sw// /_}" "no '#define QMRV_${sw} '"; }; done
[[ "$ok" == "1" ]] && pass "cu_the_six_switches_default_to_461s (SLM 1, DX 1, OT 6, RB1 1, T2S 1, POP2M 4)"
ok=1; for sw in "T2R 3" "SPP 1" "FB 0" "RZ 1"; do grep -q "^#define QMRV_${sw} " "$CU_SRC" || { ok=0; fail "cu_default_QMRV_${sw// /_}" "no '#define QMRV_${sw} '"; }; done
[[ "$ok" == "1" ]] && pass "cu_462s_switches_default (T2R 3, SPP 1, RZ 1; FB 0)"
[[ "$HARDFAIL" -gt 0 ]] && summary_exit
mkdir -p "$LOGDIR/sass" "$LOGDIR/bins"; pass "logdir_created[$LOGDIR]"
{ echo "=== $REV env (pre) $(date -Is) ==="; nvidia-smi 2>&1; "$NVCC" --version 2>&1; gcc --version 2>&1 | head -1; for n in 21 22 23 24 25; do f="$(locate "${IN[$n]}")"; [[ -n "$f" ]] && ls -lL "$f"; done; } > "$LOGDIR/00_env_pre.txt" 2>&1

banner "Building"
frame_of() { grep -A2 'Function properties for _Z15kernel_qmrv_gpu' "$1" | tr '\n' ' ' | grep -o '[0-9]* bytes stack frame, [0-9]* bytes spill stores.*Used [0-9]* registers' | sed 's/, [0-9]* bytes spill loads ptxas info *: /, /'; }
rm -f "$CU_BIN"; "$NVCC" -O3 -arch="$ARCH" -lineinfo -Xptxas -v -o "$CU_BIN" "$CU_SRC" -lcuda > "$LOGDIR/05_nvcc_${REV}.log" 2>&1
[[ -x "$CU_BIN" ]] && pass "nvcc_build[$CU_BIN]" || { fail "nvcc_build[$CU_BIN]" "$(grep -i error "$LOGDIR/05_nvcc_${REV}.log" | head -3)"; summary_exit; }
"$CUOBJDUMP" -sass "./$CU_BIN" > "$LOGDIR/sass/${CU_BIN}.txt" 2>&1
read -r D_SHA D_REAL <<< "$(sass_stat "$LOGDIR/sass/${CU_BIN}.txt" kernel_qmrv_gpu)"; D_OPS="$(sass_ops "$LOGDIR/sass/${CU_BIN}.txt" kernel_qmrv_gpu)"
FR="$(frame_of "$LOGDIR/05_nvcc_${REV}.log")"
if [[ "$SASS_CHECK" != "1" ]]; then info "S9" "not checked (SASS_CHECK=$SASS_CHECK): sha $D_SHA real $D_REAL; $FR"
elif [[ "$D_SHA" == "$QMRV_SHA_D" && "$D_REAL" == "$QMRV_REAL_D" ]]; then pass "S9_default_qmrv_sass_is_what_was_counted (sha $D_SHA, real $D_REAL; $FR)"
else fail "S9_default_qmrv_sass_differs_from_what_was_counted" "sha $D_SHA real $D_REAL, counted $QMRV_SHA_D / $QMRV_REAL_D ($FR)"; summary_exit; fi
ZB="${CU_BIN}_y"; rm -f "$ZB"; "$NVCC" -O3 -arch="$ARCH" -lineinfo -Xptxas -v $Y_FLAGS -o "$ZB" "$CU_SRC" -lcuda > "$LOGDIR/05_nvcc_${REV}_y.log" 2>&1
[[ -x "$ZB" ]] || { fail "S10_nvcc_build" "$(grep -i error "$LOGDIR/05_nvcc_${REV}_y.log" | head -3)"; summary_exit; }
"$CUOBJDUMP" -sass "./$ZB" > "$LOGDIR/sass/${ZB}.txt" 2>&1
read -r Z_SHA Z_REAL <<< "$(sass_stat "$LOGDIR/sass/${ZB}.txt" kernel_qmrv_gpu)"; Z_OPS="$(sass_ops "$LOGDIR/sass/${ZB}.txt" kernel_qmrv_gpu)"; rm -f "$ZB"
if [[ "$SASS_CHECK" != "1" ]]; then info "S10" "not checked"
elif [[ "$Z_SHA" == "$QMRV_SHA_Y" && "$Z_REAL" == "$QMRV_REAL_Y" ]]; then pass "S10_Y_build_is_461s_kernel (sha $Z_SHA, real $Z_REAL)"
else fail "S10_Y_build_differs_from_461" "sha $Z_SHA real $Z_REAL, recorded $QMRV_SHA_Y / $QMRV_REAL_Y"; summary_exit; fi
info "ops" "the default against Y (461's kernel): $(ops_delta "$Z_OPS" "$D_OPS")"
if [[ -s rev386_validation_helpers.py ]]; then rm -f "$PY_BIN"; "$CODON" build -release "$PY_SRC" > "$LOGDIR/06_codon_${REV}.log" 2>&1
  [[ -x "$PY_BIN" ]] && pass "CB_codon_build[$PY_BIN]" || { fail "CB_codon_build" "$(tail -2 "$LOGDIR/06_codon_${REV}.log")"; summary_exit; }
elif [[ "$GPU" == "1" ]]; then fail "CB_codon_build" "rev386_validation_helpers.py is not in this directory"; summary_exit
else info "CB_codon_build" "skipped (rev386_validation_helpers.py not here; GPU=0)"; fi

banner "Y2 / RS / T (CPU): the default against Y (461's kernel) -- per-record results and every counter"
STAT_RE='trips=[0-9]* t=[0-9]* rows=[0-9]* scans=[0-9]* dead=[0-9]* forced_pass=[0-9]* two=[0-9]* commit=[0-9]* undo=[0-9]* pop=[0-9]* popf=[0-9]* push=[0-9]* place=[0-9]* records=[0-9]* idle_t=[0-9]* maxsp=[0-9]*'
stat_of() { grep -o "$STAT_RE" "$1" 2>/dev/null | head -1; }
if [[ "$Y2" == "1" ]]; then
  gcc -O2 -x c -DQMRV_STATS -o "$LOGDIR/bins/cpu_sd" "$CU_SRC" -lm > "$LOGDIR/07_gcc.log" 2>&1; gcc -O2 -x c -DQMRV_STATS $Y_FLAGS -o "$LOGDIR/bins/cpu_sz" "$CU_SRC" -lm >> "$LOGDIR/07_gcc.log" 2>&1
  [[ -x "$LOGDIR/bins/cpu_sd" && -x "$LOGDIR/bins/cpu_sz" ]] || { fail "gcc_build" "$(grep -m2 error "$LOGDIR/07_gcc.log")"; summary_exit; }
  T0=$(date +%s)
  ( NQ_LOGIC=qmrv "$LOGDIR/bins/cpu_sd" 21 "${INP[21]}" "$LOGDIR/bins/y_d.bin" "$Y2_RECORDS" > "$LOGDIR/y2_d.log" 2>&1 ) &
  ( NQ_LOGIC=qmrv "$LOGDIR/bins/cpu_sz" 21 "${INP[21]}" "$LOGDIR/bins/y_z.bin" "$Y2_RECORDS" > "$LOGDIR/y2_z.log" 2>&1 ) &
  wait
  YD="$(stat_of "$LOGDIR/y2_d.log")"; YZ="$(stat_of "$LOGDIR/y2_z.log")"
  if [[ -s "$LOGDIR/bins/y_d.bin" && -n "$YD" && "$YD" == "$YZ" ]] && cmp -s "$LOGDIR/bins/y_d.bin" "$LOGDIR/bins/y_z.bin" && grep -q "qmrv_pb=1 qmrv_fsc=3 $SW_DEF" "$LOGDIR/y2_d.log" && grep -q "qmrv_pb=1 qmrv_fsc=3 $SW_Y" "$LOGDIR/y2_z.log"; then
    pass "Y2_cpu_default_equals_Y_per_record_and_in_every_counter (first $Y2_RECORDS records of N=21, total_sum=$(field "$LOGDIR/y2_d.log" total_sum), ${YD%% t=*}; $(( $(date +%s) - T0 )) s)"
  else fail "Y2_cpu_default_vs_Y" "the per-record outputs or the counters differ, or a logic line lacks its switches. default: ${YD:-none} | Y: ${YZ:-none} $(grep -m1 'QMRV-' "$LOGDIR/y2_d.log" | cut -c1-120) ($LOGDIR/y2_*.log)"; summary_exit; fi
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
    ( NQ_LOGIC=qmrv timeout "$CPU_TIMEOUT" "$LOGDIR/bins/cpu_sz" "$n" "$LOGDIR/bins/slice_N$n.bin" "$LOGDIR/bins/s${n}_z.bin" > "$LOGDIR/cpu_N${n}_z.log" 2>&1 ) &
    ( NQ_LOGIC=qmrv timeout "$CPU_TIMEOUT" "$LOGDIR/bins/cpu_sd" "$n" "$LOGDIR/bins/slice_N$n.bin" "$LOGDIR/bins/s${n}_d.bin" > "$LOGDIR/cpu_N${n}_d.log" 2>&1 ) &
  done
  wait
  for n in 21 22 23 24 25; do
    [[ -n "${INP[$n]:-}" ]] || continue
    recs=$(( $(wc -c < "$LOGDIR/bins/slice_N$n.bin" 2>/dev/null || echo 0) / 28 ))
    sd="$(stat_of "$LOGDIR/cpu_N${n}_d.log")"; sz="$(stat_of "$LOGDIR/cpu_N${n}_z.log")"
    if [[ "$recs" -eq 0 ]]; then info "T[N=$n]" "the sample is empty (every ${EVERY[$n]}-th record of ${INP[$n]}): no reading"
    elif [[ -z "$sd" || -z "$sz" ]]; then
      if grep -q 'MRV-\|OVERFLOW' "$LOGDIR/cpu_N${n}_d.log"; then fail "T[N=$n]_default_stopped" "$(grep -m1 'MRV-\|OVERFLOW' "$LOGDIR/cpu_N${n}_d.log" | cut -c1-160)"
      elif [[ "$n" == "21" ]]; then fail "T[N=21]_no_reading" "not finished within $CPU_TIMEOUT"
      else info "T[N=$n]" "not finished within $CPU_TIMEOUT ($recs records): no reading"; fi
    elif [[ -s "$LOGDIR/bins/s${n}_d.bin" && "$sd" == "$sz" ]] && cmp -s "$LOGDIR/bins/s${n}_z.bin" "$LOGDIR/bins/s${n}_d.bin"; then
      pass "T[N=$n] default == Y per record and in every counter ($recs records, every ${EVERY[$n]}-th, total_sum=$(field "$LOGDIR/cpu_N${n}_d.log" total_sum), ${sd%% t=*}, $(echo "$sd" | grep -o 'maxsp=[0-9]*'))"
    else fail "T[N=$n]_default_vs_Y" "the per-record outputs or the counters differ. default: $sd | Y: $sz ($LOGDIR/cpu_N${n}_*.log)"; fi
  done
  [[ "$HARDFAIL" -gt 0 ]] && summary_exit
else info "Y2" "left out (Y2=0)"; fi
if [[ "$GPU" != "1" ]]; then info "GPU" "GPU=0: stopping before the run"; summary_exit; fi

apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr -d ' ')"; [[ -z "$apps" ]] || { fail "G_gpu_empty_before" "compute process(es) present: $apps"; summary_exit; }
banner "GPU: ./$PY_BIN -g $NMIN $NMAX"
printf 'cell\tN\tbinary\tkernel_ms\ttotal_sum\tresults_sha\tover_461\tsm_mhz\tpower_w\ttemp_c\tclk_samples\n' > "$TSV"
CL="${REV}_crunner_logs"; [[ -d "$CL" ]] && mv "$CL" "${CL}.before_${TS}"
echo "time,sm_mhz,mem_mhz,power_w,temp_c,util_pct" > "$LOGDIR/clk.tsv"
( while true; do nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader,nounits 2>/dev/null; sleep "$CLK_INTERVAL"; done ) >> "$LOGDIR/clk.tsv" 2>/dev/null &
CLK_PID=$!; G_START="$(date -Is)"; touch "$LOGDIR/.g_start"
env -u NQ_REC_OUT -u NQ_MAX_BLOCKS -u NQ_BLOCK -u NQ_LOGIC "./$PY_BIN" -g "$NMIN" "$NMAX" > "$LOGDIR/g_stdout.log" 2>&1; G_RC=$?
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
  if [[ -n "$kms" && "$tot" == "${ORACLE[$n]}" ]] && grep -q '\[gpu-run-correctness\] MATCH' "$lg" && grep -q '\[gpu-config\] BLOCK=64 MAX_BLOCKS=1120 ' "$lg" && grep -q "\[gpu-logic\].*logic=qmrv .*qmrv_poploop=2 .*qmrv_idem=1 qmrv_noundo=1 qmrv_twocf=1 .*qmrv_posb=1 qmrv_slk=0 qmrv_pb=1 qmrv_fsc=3 $SW_DEF" "$lg" && grep -q 'local_bytes_per_thread=96 ' "$lg"; then
    pass "$T [N=$n, qmrv, 64x1120, the switches, 96 B] kernel_ms=$kms ($(hms "$kms")) total_sum=$tot MATCH = $R x 461's ${PROD[$n]}"; GMS[$n]="$kms"; GR[$n]="$R"; GSM[$n]="$c_sm"; GPW[$n]="$c_pw"
  else fail "$T" "total_sum=${tot:-?} (oracle ${ORACLE[$n]}), kernel_ms=${kms:-?}, or the log lacks MATCH / 64x1120 / '$SW_DEF' / 96 B ($lg)"; continue; fi
  info "${T}_clock" "SM $c_sm MHz ($c_hist), $c_pw W, $c_tc C ($c_n samples)"
  [[ "${sha:0:8}" == "${BINSHA[$n]}" ]] && pass "${T}_results_sha_is_productions (${sha:0:8})" || fail "${T}_results_sha" "${sha} ($out), production's is ${BINSHA[$n]}"
  if [[ -n "${REG_LO[$n]:-}" ]]; then if band "$R" "${REG_LO[$n]}" "${REG_HI[$n]}"; then pass "P_${T}_in_band ($R, registered ${REG_LO[$n]} .. ${REG_HI[$n]})"; else info "P_${T}_outside_statement" "$R (registered ${REG_LO[$n]} .. ${REG_HI[$n]})"; fi; fi
  if le "$R" "$GROSS"; then :; else fail "${T}_slower_than_461" "$R x 461 (> $GROSS): is this the registered binary?"; fi
done
if [[ -n "${GMS[23]:-}" ]]; then
  if le "${GMS[23]}" 1799999.999; then pass "P_G23_is_under_30_minutes (${GMS[23]} ms = $(hms "${GMS[23]}"); registered)"; else info "P_G23_outside_statement" "N=23 is NOT under 30 minutes: ${GMS[23]} ms = $(hms "${GMS[23]}") (registered: it goes under)"; fi
  [[ "${GSM[23]}" != "nan" ]] && info "G23_at_461s_clock" "$(awk -v r="${GR[23]}" -v c="${GSM[23]}" -v p="$PROD_CLK23" 'BEGIN{printf "%.4f", r*c/p}') x 461's (G23 x ${GSM[23]} / $PROD_CLK23 MHz; 461 ran N=23 at $PROD_CLK23 MHz, $PROD_PWR23 W; a reading, the verdict does not use it)"
fi

banner "Verdict   (lines: N=21 <= ${LINE[21]}, N=22 <= ${LINE[22]}, N=23 <= ${LINE[23]} x 461's)"
MET=1
for n in $(seq "$NMIN" "$NMAX"); do
  ln="${LINE[$n]:-}"; [[ -n "$ln" ]] || { info "ADOPT[N=$n]" "no line for this N: not judged"; continue; }
  if [[ -n "${GR[$n]:-}" ]] && le "${GR[$n]}" "$ln"; then info "ADOPT[N=$n]" "${GR[$n]} <= $ln"; else info "ADOPT[N=$n]" "${GR[$n]:-no run} : NOT <= $ln"; MET=0; fi
done
[[ "${#GMS[@]}" -eq "$(( NMAX - NMIN + 1 ))" ]] || MET=0
if [[ "$HARDFAIL" -eq 0 && "$MET" == "1" ]]; then info "ADOPTION_RULE_MET" "462 is production for N=$NMIN .. $NMAX: $(for n in $(seq "$NMIN" "$NMAX"); do printf 'N=%s %s ms (%s)  ' "$n" "${GMS[$n]}" "$(hms "${GMS[$n]}")"; done)"
else info "ADOPTION_RULE_NOT_MET" "production stays 461"; fi
summary_exit
