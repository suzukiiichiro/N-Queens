#!/usr/bin/env bash
# 460_validate.sh -- TRIAL: the same search with fewer instructions a trip. Six switches in the .cu, all 0 by default: the default
#   build is 457's kernel (production). Each variant walks the same tree node for node; what changes is how many instructions a
#   trip takes. Variants (each its own binary):
#     S  -DQMRV_SLM=1                 the row walk without the OR (8 LOP3 fewer a trip)
#     O  -DQMRV_OT=6                  once / twice from groups of three (6 LOP3 fewer)
#     P  -DQMRV_POP2M=4               the pop's two frames in one XOR a word (6 LOP3 fewer where a pop runs)
#     R  -DQMRV_RB1=1 -DQMRV_T2S=1    the rule's rows with one BREV, the two-row count without the compare (CPU and SASS only)
#     A  S + O + P + R                all of them
#     B  A and -DQMRV_DX=1            and no code at the end of the trip for "a row has no candidate"
#
#   ORDER: static -> nvcc default (S9: == 457's binary) -> nvcc the variants (SASS against what was counted beforehand) -> codon
#   (the .py is carried, not run) -> T: CPU, the first T_REC records of N=21, every variant against the default (per-record
#   results and every counter) -> W0 (the default, warm-up, not counted) -> REPS rounds of the CELLS in order -> the means ->
#   if the line is met at N=21: the faster of A and B at N=22.
#
#   HARD: S9; T (every variant == the default a record and in every counter); every cell the oracle, MATCH, production's
#       results.bin (the shape is 64 x 1120 everywhere), N=21's per-record file (adb643d6b02db8aa), the variant's switches in the
#       [gpu-logic] line, 96 B.
#   NOT HARD: a variant's SASS differing from the sha recorded below (it is what was counted with the same nvcc build off the
#       machine; a difference is reported and the cell still runs -- its time is then not the counted kernel's).
#   REGISTERED (x the mean of D): S 0.950 .. 0.985; O 0.955 .. 0.990; P 0.960 .. 0.995; A 0.880 .. 0.940; B within 0.012 of A.
#       Outside: INFO.
#   ADOPTION: all HARD; the faster of A and B <= 0.97 x D at N=21, and then <= 0.97 x 457's 238,636.844 ms at N=22
#       -> 461 makes its switches the default and runs -g 21 23. Otherwise recorded.
#
# Run:  bash 460_validate.sh 2>&1 | tee 460_validate_stdout.log     (about 12 minutes: builds and CPU 2, cells 7; with N=22 16.
#       GPU=0 stops after T.  CELLS="D A B" REPS=2 change the cells; D is the base and must be among them.)
set -u
REV=460
CU_SRC="${REV}_kernel_maxd16.cu"; PY_SRC="${REV}Py_kernel_maxd16_final.py"; CU_BIN="${REV}_kernel_maxd16"; PY_BIN="${REV}Py_kernel_maxd16_final"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"; CUOBJDUMP="${CUOBJDUMP:-/usr/local/cuda/bin/cuobjdump}"; CODON="${CODON:-codon}"; ARCH="${ARCH:-sm_86}"
GPU="${GPU:-1}"; SASS_CHECK="${SASS_CHECK:-1}"; CLK_INTERVAL="${CLK_INTERVAL:-1}"; N22="${N22:-auto}"
CELLS="${CELLS:-D S O P A B}"; REPS="${REPS:-2}"; ADOPT="${ADOPT:-0.97}"; T_REC="${T_REC:-2000}"; SHAPE=1120
P_FLAGS="-DQMRV_FSC=0"; OLD_FLAGS="-DQMRV_PB=0 -DQMRV_FSC=0"
QMRV_SHA_B=3b6358fad516d7c9; QMRV_REAL_B=671; PP_SHA_B=55ce75fbe6ddadab; PP_SHA_P=4986b76340ce5385; PP_SHA_452=480b4248e77204dc
ALL_VARIANTS="S O P R A B"
declare -A VFLAGS=([D]="" [S]="-DQMRV_SLM=1" [O]="-DQMRV_OT=6" [P]="-DQMRV_POP2M=4" [R]="-DQMRV_RB1=1 -DQMRV_T2S=1"
                   [A]="-DQMRV_SLM=1 -DQMRV_OT=6 -DQMRV_RB1=1 -DQMRV_T2S=1 -DQMRV_POP2M=4" [B]="-DQMRV_SLM=1 -DQMRV_DX=1 -DQMRV_OT=6 -DQMRV_RB1=1 -DQMRV_T2S=1 -DQMRV_POP2M=4")
# what the [gpu-logic] / [cpu-logic] line says after qmrv_fsc=3
declare -A VLOGIC=([D]="qmrv_slm=0 qmrv_dx=0 qmrv_ot=0 qmrv_rb1=0 qmrv_t2s=0 qmrv_pop2m=0" [S]="qmrv_slm=1 qmrv_dx=0 qmrv_ot=0 qmrv_rb1=0 qmrv_t2s=0 qmrv_pop2m=0"
                   [O]="qmrv_slm=0 qmrv_dx=0 qmrv_ot=6 qmrv_rb1=0 qmrv_t2s=0 qmrv_pop2m=0" [P]="qmrv_slm=0 qmrv_dx=0 qmrv_ot=0 qmrv_rb1=0 qmrv_t2s=0 qmrv_pop2m=4"
                   [R]="qmrv_slm=0 qmrv_dx=0 qmrv_ot=0 qmrv_rb1=1 qmrv_t2s=1 qmrv_pop2m=0" [A]="qmrv_slm=1 qmrv_dx=0 qmrv_ot=6 qmrv_rb1=1 qmrv_t2s=1 qmrv_pop2m=4"
                   [B]="qmrv_slm=1 qmrv_dx=1 qmrv_ot=6 qmrv_rb1=1 qmrv_t2s=1 qmrv_pop2m=4")
# the SASS of kernel_qmrv_gpu as nvcc 13.0.88 gave it off the machine on 2026-12-08 (sha, instructions without NOP)
declare -A XSHA=([S]=876c5b4e305cfb2c [O]=c0bd859c5be13037 [P]=18b55fe7996e3d2b [R]=0978921a65357bad [A]=1974ada99a63f483 [B]=dfdfa6829d3b0b66)
declare -A XREAL=([S]=660 [O]=665 [P]=656 [R]=667 [A]=634 [B]=634)
# registered bands, x the mean of D
declare -A BLO=([S]=0.950 [O]=0.955 [P]=0.960 [A]=0.880); declare -A BHI=([S]=0.985 [O]=0.990 [P]=0.995 [A]=0.940)
declare -A ORACLE=([21]=314666222712 [22]=2691008701644)
declare -A PROD=([21]=28099.406 [22]=238636.844)
declare -A BINSHA=([21]="${SHA21:-aaee8e89}" [22]="${SHA22:-756cffdf}")
RECSHA21="${RECSHA21:-adb643d6b02db8aa}"
declare -A IN=([21]="constellations_N21_6.bin.soa_ref_361.bin.maxd14only_363.bin.sched394f.bin" [22]="constellations_N22_7.bin.soa_ref_361.bin.maxd14only_363.bin.sched394f.bin")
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

vbin() { [[ "$1" == "D" ]] && echo "$CU_BIN" || echo "${CU_BIN}_${1,,}"; }
banner "460: static   (cells: $CELLS, $REPS rounds; the line: <= $ADOPT x D)"
case " $CELLS " in *" D "*) ;; *) fail "cells" "CELLS must contain D (the base)"; summary_exit;; esac
for c in $CELLS; do [[ -n "${VLOGIC[$c]:-}" && "$c" != "R" ]] || { fail "cells" "unknown cell '$c' (D S O P A B)"; summary_exit; }; done
for f in "$CU_SRC" "$PY_SRC"; do [[ -s "$f" ]] && pass "file_present[$f]" || { fail "file_present[$f]" "missing"; summary_exit; }; done
declare -A INP
INP[21]="$(locate "${IN[21]}")"
[[ -n "${INP[21]}" ]] && pass "input_located[N=21] ${INP[21]}" || { fail "input_located[N=21]" "${IN[21]} not found"; summary_exit; }
grep -q '^REV_TAG:str="460"' "$PY_SRC" && pass "source_rev_tag_is_460" || fail "source_rev_tag_is_460" "REV_TAG is not 460"
grep -q 'CRunnerEntry(17,"./460_kernel_maxd16","NQ_BLOCK=64 NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 "' "$PY_SRC" && pass "source_table_entry_460_binary" || fail "source_table_entry_460_binary" "the maxd17 entry does not name ./460_kernel_maxd16"
grep -q '^A10G_FINAL_DEFAULT_MAX_BLOCKS:int=1120 ' "$PY_SRC" && pass "py_default_shape_is_still_1120" || fail "py_default_shape_is_still_1120" "A10G_FINAL_DEFAULT_MAX_BLOCKS is not 1120"
# the note is looked for anywhere in the text before "import gpu" (the docstrings), whatever its heading or layout: Suzuki edits them.
awk '/^import gpu$/{exit} {print}' "$PY_SRC" | grep -q '460' && pass "py_revision_note_present (460 is named in the docstrings)" || fail "py_revision_note_present" "the text before 'import gpu' does not name 460"
grep -q 'rev460' "$CU_SRC" && pass "cu_header_note_present" || fail "cu_header_note_present" "no rev460 note"
ppsha() { gcc -E -P -x c "$@" "$CU_SRC" 2>/dev/null | awk '/^static uint64_t process_queue_mrv\(/{f=1} f{print} f&&/^}/{exit}' | sha256sum | cut -c1-16; }
PB="$(ppsha)"; PP="$(ppsha $P_FLAGS)"; PO="$(ppsha $OLD_FLAGS)"
[[ "$PB" == "$PP_SHA_B" ]] && pass "cu_default_search_text_is_457s (sha $PB)" || { fail "cu_default_search_text_is_457s" "sha $PB, 457 is $PP_SHA_B"; summary_exit; }
[[ "$PP" == "$PP_SHA_P" ]] && pass "cu_FSC0_search_text_is_456s (sha $PP)" || { fail "cu_FSC0_search_text_is_456s" "sha $PP, 456 is $PP_SHA_P"; summary_exit; }
[[ "$PO" == "$PP_SHA_452" ]] && pass "cu_PB0_FSC0_search_text_is_452s (sha $PO)" || { fail "cu_PB0_FSC0_search_text_is_452s" "sha $PO, 452 is $PP_SHA_452"; summary_exit; }
grep -q '^#define QMRV_PB 1 ' "$CU_SRC" && grep -q '^#define QMRV_FSC 3 ' "$CU_SRC" && pass "cu_defaults_are_PB_1_FSC_3" || fail "cu_defaults_are_PB_1_FSC_3" "the default of QMRV_PB / QMRV_FSC"
ok=1; for sw in SLM DX OT RB1 T2S POP2M; do grep -q "^#define QMRV_${sw} 0 " "$CU_SRC" || { ok=0; fail "cu_default_of_QMRV_${sw}_is_0" "no '#define QMRV_${sw} 0 '"; }; done
[[ "$ok" == "1" ]] && pass "cu_the_six_switches_default_to_0 (SLM DX OT RB1 T2S POP2M)"
for v in $ALL_VARIANTS; do t="$(ppsha ${VFLAGS[$v]})"; [[ "$t" != "$PB" && -n "$t" ]] || { fail "cu_variant_${v}_text" "the search text with ${VFLAGS[$v]} is the default's (or did not preprocess)"; }; done
[[ "$HARDFAIL" -gt 0 ]] && summary_exit
mkdir -p "$LOGDIR/sass" "$LOGDIR/bins" "$LOGDIR/cpu"; pass "logdir_created[$LOGDIR]"
{ echo "=== $REV env (pre) $(date -Is) ==="; nvidia-smi 2>&1; "$NVCC" --version 2>&1; gcc --version 2>&1 | head -1; } > "$LOGDIR/00_env_pre.txt" 2>&1

banner "Building"
frame_of() { grep -A2 'Function properties for _Z15kernel_qmrv_gpu' "$1" | tr '\n' ' ' | grep -o '[0-9]* bytes stack frame, [0-9]* bytes spill stores.*Used [0-9]* registers' | sed 's/, [0-9]* bytes spill loads ptxas info *: /, /'; }
rm -f "$CU_BIN"; "$NVCC" -O3 -arch="$ARCH" -lineinfo -Xptxas -v -o "$CU_BIN" "$CU_SRC" -lcuda > "$LOGDIR/05_nvcc_${REV}.log" 2>&1
[[ -x "$CU_BIN" ]] && pass "nvcc_build[$CU_BIN]" || { fail "nvcc_build[$CU_BIN]" "$(grep -i error "$LOGDIR/05_nvcc_${REV}.log" | head -3)"; summary_exit; }
"$CUOBJDUMP" -sass "./$CU_BIN" > "$LOGDIR/sass/${CU_BIN}.txt" 2>&1
read -r D_SHA D_REAL <<< "$(sass_stat "$LOGDIR/sass/${CU_BIN}.txt" kernel_qmrv_gpu)"
D_OPS="$(sass_ops "$LOGDIR/sass/${CU_BIN}.txt" kernel_qmrv_gpu)"
FR="$(frame_of "$LOGDIR/05_nvcc_${REV}.log")"
if [[ "$SASS_CHECK" != "1" ]]; then info "S9" "not checked (SASS_CHECK=$SASS_CHECK): sha $D_SHA real $D_REAL; $FR"
elif [[ "$D_SHA" == "$QMRV_SHA_B" && "$D_REAL" == "$QMRV_REAL_B" ]]; then pass "S9_default_qmrv_sass_is_457s (sha $D_SHA, real $D_REAL: the production kernel; $FR)"
else fail "S9_default_qmrv_sass_differs_from_457" "sha $D_SHA real $D_REAL, recorded $QMRV_SHA_B / $QMRV_REAL_B ($FR)"; summary_exit; fi
declare -A VSASS
for v in $ALL_VARIANTS; do
  b="$(vbin "$v")"; rm -f "$b"
  "$NVCC" -O3 -arch="$ARCH" -lineinfo -Xptxas -v ${VFLAGS[$v]} -o "$b" "$CU_SRC" -lcuda > "$LOGDIR/05_nvcc_${REV}_${v}.log" 2>&1
  [[ -x "$b" ]] || { fail "nvcc_build[$b]" "$(grep -i error "$LOGDIR/05_nvcc_${REV}_${v}.log" | head -3)"; summary_exit; }
  "$CUOBJDUMP" -sass "./$b" > "$LOGDIR/sass/${b}.txt" 2>&1
  read -r V_SHA V_REAL <<< "$(sass_stat "$LOGDIR/sass/${b}.txt" kernel_qmrv_gpu)"; VSASS[$v]="$V_SHA"
  V_OPS="$(sass_ops "$LOGDIR/sass/${b}.txt" kernel_qmrv_gpu)"; VF="$(frame_of "$LOGDIR/05_nvcc_${REV}_${v}.log")"
  if [[ "$V_SHA" == "${XSHA[$v]}" && "$V_REAL" == "${XREAL[$v]}" ]]; then pass "X_${v}_sass_is_what_was_counted (sha $V_SHA, real $V_REAL = default $(( V_REAL - D_REAL )); $VF)"
  else info "X_${v}_sass_differs_from_the_count" "sha $V_SHA real $V_REAL; counted ${XSHA[$v]} / ${XREAL[$v]} ($VF) -- the cell runs, but it is not the counted kernel"; fi
  info "X_${v}_ops" "${VFLAGS[$v]} : $(ops_delta "$D_OPS" "$V_OPS")"
  [[ "$V_SHA" != "$D_SHA" ]] || { fail "X_${v}_kernel_is_the_default" "the build with ${VFLAGS[$v]} has the default's SASS"; }
done
if [[ -s rev386_validation_helpers.py ]]; then rm -f "$PY_BIN"; "$CODON" build -release "$PY_SRC" > "$LOGDIR/06_codon_${REV}.log" 2>&1
  [[ -x "$PY_BIN" ]] && pass "CB_codon_build[$PY_BIN]" || fail "CB_codon_build" "$(tail -2 "$LOGDIR/06_codon_${REV}.log")"
else info "CB_codon_build" "skipped (rev386_validation_helpers.py not here)"; fi
[[ "$HARDFAIL" -gt 0 ]] && summary_exit

banner "T: CPU, the first $T_REC records of N=21 -- every variant against the default (per-record results, every counter)"
cpu_one() { # TAG : builds and runs; leaves $LOGDIR/cpu/TAG.{log,sha,stat}
  local v="$1" b="$LOGDIR/cpu/cpu_$1" o="$LOGDIR/bins/cpu_$1.bin"
  gcc -O2 -x c -DQMRV_STATS ${VFLAGS[$v]} -o "$b" "$CU_SRC" -lm > "$LOGDIR/cpu/$v.build.log" 2>&1 || { echo BUILD_FAILED > "$LOGDIR/cpu/$v.stat"; return; }
  NQ_LOGIC=qmrv "$b" 21 "${INP[21]}" "$o" "$T_REC" > "$LOGDIR/cpu/$v.log" 2>&1
  echo "rc=$?" > "$LOGDIR/cpu/$v.rc"
  { [[ -s "$o" ]] && sha256sum "$o" | cut -c1-16 || echo "-"; } > "$LOGDIR/cpu/$v.sha"
  grep -o 'trips=[0-9]* t=[0-9]* rows=[0-9]* scans=[0-9]* dead=[0-9]* forced_pass=[0-9]* two=[0-9]* commit=[0-9]* undo=[0-9]* pop=[0-9]* popf=[0-9]* push=[0-9]* place=[0-9]* records=[0-9]* idle_t=[0-9]* maxsp=[0-9]*' "$LOGDIR/cpu/$v.log" | head -1 > "$LOGDIR/cpu/$v.stat"
  rm -f "$o" "$b"
}
T0=$(date +%s)
for v in D $ALL_VARIANTS; do cpu_one "$v" & done; wait
C_SHA="$(cat "$LOGDIR/cpu/D.sha" 2>/dev/null)"; C_STAT="$(cat "$LOGDIR/cpu/D.stat" 2>/dev/null)"; C_TOT="$(field "$LOGDIR/cpu/D.log" total_sum)"
if [[ -n "$C_STAT" && "$C_STAT" != "BUILD_FAILED" && "$C_SHA" != "-" && "$(cat "$LOGDIR/cpu/D.rc")" == "rc=0" ]] && grep -q "\[cpu-logic\].*qmrv_pb=1 qmrv_fsc=3 ${VLOGIC[D]}" "$LOGDIR/cpu/D.log"; then
  pass "T_D_cpu_default [$T_REC records: total_sum=$C_TOT, per-record sha $C_SHA; ${C_STAT%% t=*}, $(echo "$C_STAT" | grep -o 'scans=[0-9]*')] ($(( $(date +%s) - T0 )) s for the seven builds and runs)"
else fail "T_D_cpu_default" "the default's CPU build or run: $(tail -2 "$LOGDIR/cpu/D.build.log" 2>/dev/null | tr '\n' ' ') $(tail -1 "$LOGDIR/cpu/D.log" 2>/dev/null | cut -c1-160)"; summary_exit; fi
for v in $ALL_VARIANTS; do
  s="$(cat "$LOGDIR/cpu/$v.sha" 2>/dev/null)"; st="$(cat "$LOGDIR/cpu/$v.stat" 2>/dev/null)"
  if ! grep -q "\[cpu-logic\].*qmrv_pb=1 qmrv_fsc=3 ${VLOGIC[$v]}" "$LOGDIR/cpu/$v.log" 2>/dev/null; then fail "T_${v}_cpu_build_is_the_variant" "the [cpu-logic] line lacks '${VLOGIC[$v]}' ($(tail -1 "$LOGDIR/cpu/$v.build.log" 2>/dev/null | cut -c1-140))"
  elif [[ "$s" == "$C_SHA" && "$st" == "$C_STAT" ]]; then pass "T_${v}_cpu_same_records_and_counters (${VFLAGS[$v]})"
  else fail "T_${v}_cpu_differs_from_the_default" "per-record sha $s (default $C_SHA); counters: $st (default: $C_STAT) $(grep -m1 -E 'QMRV|abort|rror' "$LOGDIR/cpu/$v.log" | cut -c1-140)"; fi
done
[[ "$HARDFAIL" -gt 0 ]] && summary_exit
if [[ "$GPU" != "1" ]]; then info "GPU" "GPU=0: stopping after T"; summary_exit; fi

printf 'cell\tN\tvariant\tkernel_ms\ttotal_sum\tresults_sha\tper_record_sha\tsm_mhz\tpower_w\ttemp_c\tclk_samples\n' > "$TSV"
gpu_empty() { local apps; apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr -d ' ')"; [[ -z "$apps" ]] || { fail "$1_gpu_empty_before" "compute process(es) present: $apps"; return 1; }; }
LOGIC_RE='\[gpu-logic\].*logic=qmrv .*qmrv_poploop=2 .*qmrv_idem=1 qmrv_noundo=1 qmrv_twocf=1 .*qmrv_posb=1 qmrv_slk=0 qmrv_pb=1 qmrv_fsc=3 '
declare -A KMS; declare -A PWR; declare -A SMC
run_cell() { # TAG N VARIANT
  local tag="$1" n="$2" v="$3" bin lg="$LOGDIR/cell_$1.log" out="$LOGDIR/bins/$1_results.bin" rec="$LOGDIR/bins/$1_rec.bin"; bin="$(vbin "$3")"
  gpu_empty "$tag" || return 1
  echo "time,sm_mhz,mem_mhz,power_w,temp_c,util_pct" > "$LOGDIR/clk_${tag}.tsv"
  ( while true; do nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader,nounits 2>/dev/null; sleep "$CLK_INTERVAL"; done ) >> "$LOGDIR/clk_${tag}.tsv" 2>/dev/null &
  local clkpid=$! rc
  env -u NQ_PAD_MB -u NQ_CARVEOUT -u NQ_EXTRA_CTX -u NQ_LAYOUT NQ_REC_OUT="$rec" NQ_BLOCK=64 NQ_MAX_BLOCKS="$SHAPE" NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 \
    timeout --signal=TERM --kill-after=60s 30m "./$bin" "$n" "${INP[$n]}" "$out" "${ORACLE[$n]}" > "$lg" 2>&1; rc=$?
  kill "$clkpid" 2>/dev/null; wait "$clkpid" 2>/dev/null || true
  local kms tot sha="-" rsha="-" rsz=0 c_sm c_pw c_tc c_n c_hist; kms="$(field "$lg" kernel_ms)"; tot="$(field "$lg" total_sum)"
  [[ -s "$out" ]] && sha="$(sha256sum "$out" | cut -c1-8)"; rm -f "$out"
  [[ -s "$rec" ]] && { rsha="$(sha256sum "$rec" | cut -c1-16)"; rsz="$(stat -c %s "$rec")"; }; rm -f "$rec"
  read -r c_sm c_pw c_tc c_n c_hist <<< "$(clk_stat "$LOGDIR/clk_${tag}.tsv" "$(stat -c %Y "$lg")" "${kms:-0}")"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$tag" "$n" "$v" "${kms:-?}" "${tot:-?}" "$sha" "$rsha" "$c_sm" "$c_pw" "$c_tc" "$c_n" >> "$TSV"
  if ! { [[ "$rc" == "0" && -n "$kms" && "$tot" == "${ORACLE[$n]}" ]] && grep -q '\[gpu-run-correctness\] MATCH' "$lg" && grep -q "\[gpu-config\] BLOCK=64 MAX_BLOCKS=${SHAPE} " "$lg" && grep -q "${LOGIC_RE}${VLOGIC[$v]}" "$lg" && grep -q 'local_bytes_per_thread=96 ' "$lg"; }; then
    fail "$tag" "rc=$rc total_sum=${tot:-?} (oracle ${ORACLE[$n]}), kernel_ms=${kms:-?}, or the log lacks MATCH / 64x${SHAPE} / '${VLOGIC[$v]}' / 96 B ($(tail -1 "$lg" | cut -c1-120))"; return 1; fi
  if [[ "$sha" != "${BINSHA[$n]}" ]]; then fail "${tag}_results_sha" "$sha, production's at 64x${SHAPE} is ${BINSHA[$n]}"; return 1; fi
  if [[ "$rsha" == "-" || "$rsz" != "$(( $(stat -c %s "${INP[$n]}") / 28 * 8 ))" ]]; then fail "${tag}_per_record_file" "no per-record file, or $rsz bytes is not 8 x the records of the input"; return 1; fi
  if [[ "$n" == "21" && "$rsha" != "$RECSHA21" ]]; then fail "${tag}_per_record_results_differ" "sha $rsha, N=21's is $RECSHA21 (459: 457's and 456's kernels)"; return 1; fi
  KMS[$tag]="$kms"; PWR[$tag]="$c_pw"; SMC[$tag]="$c_sm"
  pass "$tag [N=$n, $v${VFLAGS[$v]:+: }${VFLAGS[$v]}] kernel_ms=$kms total_sum=$tot MATCH; results sha $sha = production's; per-record sha ${rsha:0:8}$([[ "$n" == "21" ]] && echo " = N=21's") | SM $c_sm MHz ($c_hist), $c_pw W, $c_tc C"
}
banner "N=21, 64 x $SHAPE: W0 (warm-up), then $REPS rounds of { $CELLS }"
run_cell W0 21 D || summary_exit
info "W0" "warm-up, not counted (${KMS[W0]} ms = $(ratio "${KMS[W0]}" "${PROD[21]}") x 457's ${PROD[21]})"
for r in $(seq 1 "$REPS"); do for c in $CELLS; do run_cell "${c}_${r}" 21 "$c" || summary_exit; done; done
mean_of() { local key="$1" which="$2" s=0 n=0 r v; for r in $(seq 1 "$REPS"); do if [[ "$which" == "k" ]]; then v="${KMS[${key}_${r}]}"; elif [[ "$which" == "p" ]]; then v="${PWR[${key}_${r}]}"; else v="${SMC[${key}_${r}]}"; fi; s="$(awk -v a="$s" -v b="$v" 'BEGIN{printf "%.3f", a+b}')"; n=$((n+1)); done; awk -v s="$s" -v n="$n" 'BEGIN{printf "%.3f", s/n}'; }
declare -A MEAN; declare -A MPW; declare -A MSM; declare -A REL
for c in $CELLS; do MEAN[$c]="$(mean_of "$c" k)"; MPW[$c]="$(mean_of "$c" p)"; MSM[$c]="$(mean_of "$c" s)"; done
for c in $CELLS; do REL[$c]="$(ratio "${MEAN[$c]}" "${MEAN[D]}")"
  info "cell[$c]" "mean ${MEAN[$c]} ms = ${REL[$c]} x D ; $(for r in $(seq 1 "$REPS"); do printf '%s ' "${KMS[${c}_${r}]}"; done)ms ; ${MPW[$c]} W, SM ${MSM[$c]} MHz ; SASS ${VSASS[$c]:-$D_SHA}${VFLAGS[$c]:+ ; }${VFLAGS[$c]}"; done
info "base" "D mean ${MEAN[D]} ms = $(ratio "${MEAN[D]}" "${PROD[21]}") x 457's ${PROD[21]} ; the rounds differ by $(awk -v a="${KMS[D_1]}" -v b="${KMS[D_${REPS}]}" 'BEGIN{d=(b-a)/a*100; printf "%+.2f %%", d}')"
for c in S O P A; do [[ -n "${REL[$c]:-}" ]] || continue
  if band "${REL[$c]}" "${BLO[$c]}" "${BHI[$c]}"; then pass "P_${c}_in_band (${REL[$c]}, registered ${BLO[$c]} .. ${BHI[$c]})"; else info "P_${c}_outside_statement" "$c = ${REL[$c]} x D (registered ${BLO[$c]} .. ${BHI[$c]})"; fi; done
if [[ -n "${REL[A]:-}" && -n "${REL[B]:-}" ]]; then dab="$(awk -v a="${REL[A]}" -v b="${REL[B]}" 'BEGIN{d=b-a; if (d<0) d=-d; printf "%.4f", d}')"
  if le "$dab" 0.012; then pass "P_B_within_0.012_of_A (A ${REL[A]}, B ${REL[B]})"; else info "P_B_outside_statement" "A ${REL[A]}, B ${REL[B]}: $dab apart (registered <= 0.012)"; fi; fi
[[ -n "${REL[A]:-}" ]] && info "ruler" "A = ${REL[A]} x D. Counted beforehand: 0.900 by the ruler (weights), 0.923 by the number of instructions a trip. S ${REL[S]:--} (0.964), O ${REL[O]:--} (0.969), P ${REL[P]:--} (0.973)."

banner "Verdict at N=21   (the line: <= $ADOPT x D)"
BEST=""; for c in A B; do [[ -n "${REL[$c]:-}" ]] || continue; { [[ -z "$BEST" ]] || le "${MEAN[$c]}" "${MEAN[$BEST]}"; } && BEST="$c"; done
if [[ -z "$BEST" ]]; then info "ADOPTION_RULE_NOT_MET" "neither A nor B was run"; summary_exit; fi
if ! le "${REL[$BEST]}" "$ADOPT"; then
  info "ADOPT[N=21]" "the faster of A and B is $BEST = ${REL[$BEST]} x D : NOT <= $ADOPT"
  info "ADOPTION_RULE_NOT_MET" "production stays 457. The cells' ratios are the record."
  summary_exit
fi
info "ADOPT[N=21]" "$BEST = ${REL[$BEST]} x D <= $ADOPT"
INP[22]="$(locate "${IN[22]}")"
if [[ "$N22" == "0" || -z "${INP[22]}" ]]; then info "N22" "left out (N22=$N22, input $([[ -n "${INP[22]}" ]] && echo found || echo "not found")): the line is met at N=21 only"; summary_exit; fi
banner "N=22: $BEST   (the line: <= $ADOPT x 457's ${PROD[22]} ms)"
run_cell "T22_${BEST}" 22 "$BEST" || summary_exit
R22="$(ratio "${KMS[T22_${BEST}]}" "${PROD[22]}")"
if le "$R22" "$ADOPT"; then info "ADOPT[N=22]" "$R22 <= $ADOPT"; info "ADOPTION_RULE_MET" "$BEST (${VFLAGS[$BEST]}): N=21 ${REL[$BEST]} x D, N=22 $R22 x 457 -> 461 makes these switches the default and runs -g 21 23 (N=23 sits at the power cap: judged there)"
else info "ADOPT[N=22]" "$R22 : NOT <= $ADOPT"; info "ADOPTION_RULE_NOT_MET" "production stays 457"; fi
summary_exit
