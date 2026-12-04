#!/usr/bin/env bash
# 452_validate.sh -- PRODUCTION SWITCH: QMRV_CK2 2 + QMRV_BITSH 1 + QMRV_RPOS 1 are the defaults (451's variant tb); -g 21 23
#   through the .py, the form of 447.
#
#   ORDER: static -> nvcc default (S9: == 451's tb binary) -> S10 (the three-zeros build == 447's kernel) -> Y2 (CPU: default ==
#   three-zeros per record) -> RS (rowscan, N=21) -> G: ./452Py_kernel_maxd16_final -g 21 23.
#
#   HARD: S9, S10, Y2, RS; at each N the oracle, production's results.bin, the logic line.
#   ADOPTION: all HARD, and kernel_ms <= 0.97 x 447's at each N of ADOPT_NS. ADOPT_NS is set BEFORE the run and printed:
#       default "21 22 23" (447's rule). ADOPT_NS="22 23" judges on the two long runs only (N=21 must still be correct and
#       not slower than 447).
#   REGISTERED: G21 0.965 .. 0.980 x 447 (451: 0.9719 / 0.9772 -- it may miss 0.97), G22 0.955 .. 0.970 (by hand 14:20: 0.9625),
#       G23 0.950 .. 0.970.
#
# Run:  bash 452_validate.sh 2>&1 | tee 452_validate_stdout.log        (about 45 minutes: N=23 is 37)
set -u
REV=452
CU_SRC="${REV}_kernel_maxd16.cu"; PY_SRC="${REV}Py_kernel_maxd16_final.py"; CU_BIN="${REV}_kernel_maxd16"; PY_BIN="${REV}Py_kernel_maxd16_final"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"; CUOBJDUMP="${CUOBJDUMP:-/usr/local/cuda/bin/cuobjdump}"; CODON="${CODON:-codon}"; ARCH="${ARCH:-sm_86}"
GPU="${GPU:-1}"; SASS_CHECK="${SASS_CHECK:-1}"; Y2="${Y2:-1}"; Y2_RECORDS="${Y2_RECORDS:-1000}"; N22="${N22:-auto}"; CLK_INTERVAL="${CLK_INTERVAL:-2}"
NMIN="${NMIN:-21}"; NMAX="${NMAX:-23}"; ADOPT="${ADOPT:-0.97}"; ADOPT_NS="${ADOPT_NS:-21 22 23}"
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


banner "452: static   (ADOPT_NS = $ADOPT_NS, set before the run)"
for f in "$CU_SRC" "$PY_SRC"; do [[ -s "$f" ]] && pass "file_present[$f]" || { fail "file_present[$f]" "missing"; summary_exit; }; done
INP21="$(locate "$IN21_NAME")"
[[ -n "$INP21" ]] && pass "input_located[N=21] $INP21" || { fail "input_located[N=21]" "$IN21_NAME not found"; summary_exit; }
grep -q '^REV_TAG:str="452"' "$PY_SRC" && pass "source_rev_tag_is_452" || fail "source_rev_tag_is_452" "REV_TAG is not 452"
grep -q 'CRunnerEntry(17,"./452_kernel_maxd16","NQ_BLOCK=64 NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 "' "$PY_SRC" && pass "source_table_entry_452_binary" || fail "source_table_entry_452_binary" "the maxd17 entry does not name ./452_kernel_maxd16"
grep -q '^## 452' "$PY_SRC" && pass "py_revision_note_present" || fail "py_revision_note_present" "no '## 452 ...' block in the docstring"
grep -q 'rev452' "$CU_SRC" && pass "cu_header_note_present" || fail "cu_header_note_present" "no rev452 note"
ppsha() { gcc -E -P -x c "$@" "$CU_SRC" 2>/dev/null | awk '/^static uint64_t process_queue_mrv\(/{f=1} f{print} f&&/^}/{exit}' | sha256sum | cut -c1-16; }
PP="$(ppsha)"; PZ="$(ppsha $ZERO_FLAGS)"
[[ "$PP" == "$PP_SHA_TB" ]] && pass "cu_default_search_text_is_451s_tb (sha $PP)" || { fail "cu_default_search_text_is_451s_tb" "sha $PP, 451's tb is $PP_SHA_TB"; summary_exit; }
[[ "$PZ" == "$PP_SHA_447" ]] && pass "cu_three_zeros_search_text_is_447s (sha $PZ)" || { fail "cu_three_zeros_search_text_is_447s" "sha $PZ, 447 is $PP_SHA_447"; summary_exit; }
grep -q '^#define QMRV_CK2 2 ' "$CU_SRC" && grep -q '^#define QMRV_BITSH 1 ' "$CU_SRC" && grep -q '^#define QMRV_RPOS 1 ' "$CU_SRC" && pass "cu_defaults_are_CK2_2_BITSH_1_RPOS_1" || fail "cu_defaults" "the three defaults"
[[ "$HARDFAIL" -gt 0 ]] && summary_exit
mkdir -p "$LOGDIR/sass" "$LOGDIR/bins"; pass "logdir_created[$LOGDIR]"
{ echo "=== $REV env (pre) $(date -Is) ==="; nvidia-smi 2>&1; "$NVCC" --version 2>&1; } > "$LOGDIR/00_env_pre.txt" 2>&1

banner "Building"
rm -f "$CU_BIN"; "$NVCC" -O3 -arch="$ARCH" -lineinfo -Xptxas -v -o "$CU_BIN" "$CU_SRC" -lcuda > "$LOGDIR/05_nvcc_${REV}.log" 2>&1
[[ -x "$CU_BIN" ]] && pass "nvcc_build[$CU_BIN]" || { fail "nvcc_build[$CU_BIN]" "$(grep -i error "$LOGDIR/05_nvcc_${REV}.log" | head -3)"; summary_exit; }
"$CUOBJDUMP" -sass "./$CU_BIN" > "$LOGDIR/sass/${CU_BIN}.txt" 2>&1
read -r D_SHA D_REAL <<< "$(sass_stat "$LOGDIR/sass/${CU_BIN}.txt" kernel_qmrv_gpu)"
FR="$(grep -A2 'Function properties for _Z15kernel_qmrv_gpu' "$LOGDIR/05_nvcc_${REV}.log" | tr '\n' ' ' | grep -o '[0-9]* bytes stack frame, [0-9]* bytes spill stores.*Used [0-9]* registers' | sed 's/, [0-9]* bytes spill loads ptxas info *: /, /')"
if [[ "$SASS_CHECK" != "1" ]]; then info "S9" "not checked (SASS_CHECK=$SASS_CHECK): sha $D_SHA real $D_REAL"
elif [[ "$D_SHA" == "$QMRV_SHA_TB" && "$D_REAL" == "$QMRV_REAL_TB" ]]; then pass "S9_default_qmrv_sass_is_451s_tb (sha $D_SHA, real $D_REAL; $FR)"
else fail "S9_default_qmrv_sass_differs_from_451s_tb" "sha $D_SHA real $D_REAL, recorded $QMRV_SHA_TB / $QMRV_REAL_TB"; summary_exit; fi
ZB="${CU_BIN}_zero"; rm -f "$ZB"; "$NVCC" -O3 -arch="$ARCH" -lineinfo -Xptxas -v $ZERO_FLAGS -o "$ZB" "$CU_SRC" -lcuda > "$LOGDIR/05_nvcc_${REV}_zero.log" 2>&1
[[ -x "$ZB" ]] || { fail "S10_nvcc_build" "$(grep -i error "$LOGDIR/05_nvcc_${REV}_zero.log" | head -3)"; summary_exit; }
"$CUOBJDUMP" -sass "./$ZB" > "$LOGDIR/sass/${ZB}.txt" 2>&1
read -r Z_SHA Z_REAL <<< "$(sass_stat "$LOGDIR/sass/${ZB}.txt" kernel_qmrv_gpu)"; rm -f "$ZB"
if [[ "$SASS_CHECK" != "1" ]]; then info "S10" "not checked"
elif [[ "$Z_SHA" == "$QMRV_SHA_447" && "$Z_REAL" == "$QMRV_REAL_447" ]]; then pass "S10_three_zeros_build_is_447s_kernel (sha $Z_SHA, real $Z_REAL)"
else fail "S10_three_zeros_build_differs_from_447" "sha $Z_SHA real $Z_REAL, recorded $QMRV_SHA_447 / $QMRV_REAL_447"; summary_exit; fi
if [[ -s rev386_validation_helpers.py ]]; then rm -f "$PY_BIN"; "$CODON" build -release "$PY_SRC" > "$LOGDIR/06_codon_${REV}.log" 2>&1
  [[ -x "$PY_BIN" ]] && pass "CB_codon_build[$PY_BIN]" || { fail "CB_codon_build" "$(tail -2 "$LOGDIR/06_codon_${REV}.log")"; summary_exit; }
else fail "CB_codon_build" "rev386_validation_helpers.py is not in this directory"; summary_exit; fi

banner "Y2 / RS (CPU)"
if [[ "$Y2" == "1" ]]; then
  gcc -O2 -fopenmp -x c -o "$LOGDIR/bins/cpu_d" "$CU_SRC" -lm > "$LOGDIR/07_gcc.log" 2>&1; gcc -O2 -fopenmp -x c $ZERO_FLAGS -o "$LOGDIR/bins/cpu_z" "$CU_SRC" -lm >> "$LOGDIR/07_gcc.log" 2>&1
  NQ_LOGIC=qmrv "$LOGDIR/bins/cpu_d" 21 "$INP21" "$LOGDIR/bins/y_d.bin" "$Y2_RECORDS" > "$LOGDIR/y2_d.log" 2>&1
  NQ_LOGIC=qmrv "$LOGDIR/bins/cpu_z" 21 "$INP21" "$LOGDIR/bins/y_z.bin" "$Y2_RECORDS" > "$LOGDIR/y2_z.log" 2>&1
  if [[ -s "$LOGDIR/bins/y_d.bin" ]] && cmp -s "$LOGDIR/bins/y_d.bin" "$LOGDIR/bins/y_z.bin"; then pass "Y2_cpu_default_equals_three_zeros_per_record (first $Y2_RECORDS records of N=21, total_sum=$(field "$LOGDIR/y2_d.log" total_sum))"
  else fail "Y2_cpu_default_vs_three_zeros" "the per-record outputs differ ($LOGDIR/y2_*.log)"; summary_exit; fi
  NQ_LOGIC=rowscan "$LOGDIR/bins/cpu_d" 21 "$INP21" /dev/null > "$LOGDIR/rowscan_N21.log" 2>&1
  grep -q 'table_ne_masks=0 verdict=OK' "$LOGDIR/rowscan_N21.log" && pass "RS_rowscan_N21 ($(grep -o 'records=[0-9]*' "$LOGDIR/rowscan_N21.log" | head -1), table_ne_masks=0)" || { fail "RS_rowscan_N21" "$(tail -1 "$LOGDIR/rowscan_N21.log" | cut -c1-160)"; summary_exit; }
else info "Y2" "left out (Y2=0)"; fi
if [[ "$GPU" != "1" ]]; then info "GPU" "GPU=0: stopping before the run"; summary_exit; fi

apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr -d ' ')"; [[ -z "$apps" ]] || { fail "G_gpu_empty_before" "compute process(es) present: $apps"; summary_exit; }
banner "GPU: ./$PY_BIN -g $NMIN $NMAX"
printf 'cell\tN\tbinary\tkernel_ms\ttotal_sum\tresults_sha\tover_447\n' > "$TSV"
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
  if [[ -n "$kms" && "$tot" == "${ORACLE[$n]}" ]] && grep -q '\[gpu-run-correctness\] MATCH' "$lg" && grep -q '\[gpu-config\] BLOCK=64 MAX_BLOCKS=1120 ' "$lg" && grep -q '\[gpu-logic\].*logic=qmrv .*qmrv_poploop=2 .*qmrv_idem=1 qmrv_noundo=1 qmrv_twocf=1 .*qmrv_posb=1 qmrv_slk=0' "$lg"; then
    pass "$T [N=$n, qmrv, 64x1120] kernel_ms=$kms ($(hms "$kms")) total_sum=$tot MATCH = $R x 447's ${PROD[$n]}"; GMS[$n]="$kms"; GR[$n]="$R"
  else fail "$T" "total_sum=${tot:-?} (oracle ${ORACLE[$n]}), kernel_ms=${kms:-?}, or the log lacks MATCH / 64x1120 / the switches ($lg)"; continue; fi
  [[ "${sha:0:8}" == "${BINSHA[$n]}" ]] && pass "${T}_results_sha_is_productions (${sha:0:8})" || fail "${T}_results_sha" "${sha} ($out), production's is ${BINSHA[$n]}"
  if [[ -n "${REG_LO[$n]:-}" ]]; then if band "$R" "${REG_LO[$n]}" "${REG_HI[$n]}"; then pass "P_${T}_in_band ($R, registered ${REG_LO[$n]} .. ${REG_HI[$n]})"; else info "P_${T}_outside_statement" "$R (registered ${REG_LO[$n]} .. ${REG_HI[$n]})"; fi; fi
  if le 1.000 "$R" && [[ "$R" != "1.0000" ]]; then fail "${T}_slower_than_447" "$R x 447"; fi
done

banner "Verdict   (ADOPT_NS = $ADOPT_NS)"
MET=1
for n in $ADOPT_NS; do
  if [[ -n "${GR[$n]:-}" ]] && le "${GR[$n]}" "$ADOPT"; then info "ADOPT[N=$n]" "${GR[$n]} <= $ADOPT"; else info "ADOPT[N=$n]" "${GR[$n]:-no run} : NOT <= $ADOPT"; MET=0; fi
done
[[ "${#GMS[@]}" -eq "$(( NMAX - NMIN + 1 ))" ]] || MET=0
if [[ "$HARDFAIL" -eq 0 && "$MET" == "1" ]]; then info "ADOPTION_RULE_MET" "452 is production for N=$NMIN .. $NMAX: $(for n in $(seq "$NMIN" "$NMAX"); do printf 'N=%s %s ms (%s)  ' "$n" "${GMS[$n]}" "$(hms "${GMS[$n]}")"; done)"
else info "ADOPTION_RULE_NOT_MET" "production stays 447"; fi
summary_exit
