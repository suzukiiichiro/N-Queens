#!/usr/bin/env bash
# 451_validate.sh -- TRIAL (tb, t) and MEASUREMENT (k32, kf). The default build is 447's kernel.
#
#   Trial:       tb (-DQMRV_CK2=2 -DQMRV_BITSH=1 -DQMRV_RPOS=1: the byte row table of 450's t and 448's two pieces)
#                t  (-DQMRV_CK2=2, again: 450 measured it once, 0.9901)
#   Measurement: k32 (-DQMRV_CK2=4: 449's save as six 32-bit stores instead of three 64-bit ones)
#                kf  (-DQMRV_CK2=5: ONE saved state at a fixed address)
#   CPU (2026-12-04): all four == default per record; tb and t are 447's search trip for trip.
#
#   ORDER: static -> nvcc default (S9) -> builds (frame, opcode counts) -> Y2 (CPU) -> cells at N=21: A21, tb, t, A21b, tb, t,
#   then k32, kf (slow if the stores cost as in 449: two minutes each) -> N=22 for the best of tb / t if it is <= 0.97.
#   GPU=0 stops after the builds.
#
#   HARD: every cell's oracle and results sha; S9; Y2.
#   ADOPTION: tb or t <= 0.97 x A21 at N=21 AND <= 0.97 x 447 at N=22 -> 452 makes it the default. Otherwise 447 stays.
#   PRE-REGISTERED:
#     P1  tb at N=21 is 0.955 .. 0.985 x A21 (0.990 x 0.980).   Refuted: >= 1.000.
#     P2  k32 is >= 2.0 x A21 (the bytes cost, not the width of the store).   Refuted: < 1.5 x.
#     P3  kf  is >= 2.0 x A21 (it is not the computed address).               Refuted: < 1.5 x.
#
# Run:  bash 451_validate.sh 2>&1 | tee 451_validate_stdout.log        (about 9 minutes; with N=22, 14)
set -u
REV=451
CU_SRC="${REV}_kernel_maxd16.cu"; PY_SRC="${REV}Py_kernel_maxd16_final.py"; CU_BIN="${REV}_kernel_maxd16"; PY_BIN="${REV}Py_kernel_maxd16_final"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"; CUOBJDUMP="${CUOBJDUMP:-/usr/local/cuda/bin/cuobjdump}"; CODON="${CODON:-codon}"; ARCH="${ARCH:-sm_86}"
GPU="${GPU:-1}"; SASS_CHECK="${SASS_CHECK:-1}"; Y2="${Y2:-1}"; Y2_RECORDS="${Y2_RECORDS:-1000}"; N22="${N22:-auto}"; CLK_INTERVAL="${CLK_INTERVAL:-2}"
VARIANTS="${VARIANTS:-tb t}"; MEAS="${MEAS:-k32 kf}"
ENVP="NQ_MAX_BLOCKS=1120 NQ_BLOCK=64 NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128"
ORACLE21=314666222712; ORACLE22=2691008701644; SHA21=aaee8e8926b718e2; SHA22=756cffdfaf5043e6
QMRV_SHA_447=7738e911e7606793; QMRV_REAL_447=806; PP_SHA_447=ef50c4f96e24415d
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
vflags() { case "$1" in tb) echo "-DQMRV_CK2=2 -DQMRV_BITSH=1 -DQMRV_RPOS=1";; t) echo "-DQMRV_CK2=2";; k32) echo "-DQMRV_CK2=4";; kf) echo "-DQMRV_CK2=5";; *) echo "";; esac; }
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

banner "451: static"
for f in "$CU_SRC" "$PY_SRC"; do [[ -s "$f" ]] && pass "file_present[$f]" || { fail "file_present[$f]" "missing"; summary_exit; }; done
INP21="$(locate "$IN21_NAME")"; INP22="$(locate "$IN22_NAME")"
[[ -n "$INP21" ]] && pass "input_located[N=21] $INP21" || { fail "input_located[N=21]" "$IN21_NAME not found here or in ../15Bit_codon_GPU_C-Runner"; summary_exit; }
[[ -n "$INP22" ]] && pass "input_located[N=22] $INP22" || info "input_located[N=22]" "not found: the N=22 cell will be left out"
grep -q '^REV_TAG:str="451"' "$PY_SRC" && pass "source_rev_tag_is_451" || fail "source_rev_tag_is_451" "REV_TAG is not 451"
grep -q 'CRunnerEntry(17,"./451_kernel_maxd16","NQ_BLOCK=64 NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 "' "$PY_SRC" && pass "source_table_entry_451_binary" || fail "source_table_entry_451_binary" "the maxd17 entry does not name ./451_kernel_maxd16"
grep -q '^## 451' "$PY_SRC" && pass "py_revision_note_present" || fail "py_revision_note_present" "no '## 451 ...' block in the docstring"
grep -q 'rev451' "$CU_SRC" && pass "cu_header_note_present" || fail "cu_header_note_present" "no rev451 note"
PP="$(gcc -E -P -x c "$CU_SRC" 2>/dev/null | awk '/^static uint64_t process_queue_mrv\(/{f=1} f{print} f&&/^}/{exit}' | sha256sum | cut -c1-16)"
[[ "$PP" == "$PP_SHA_447" ]] && pass "cu_default_search_text_is_447s (preprocessed process_queue_mrv, sha $PP)" || { fail "cu_default_search_text_is_447s" "sha $PP, 447 is $PP_SHA_447"; summary_exit; }
grep -q '^#define QMRV_BITSH 0 ' "$CU_SRC" && grep -q '^#define QMRV_RPOS 0 ' "$CU_SRC" && grep -q '^#define QMRV_CK2 0 ' "$CU_SRC" && pass "cu_new_switches_default_0" || fail "cu_new_switches_default_0" "QMRV_CK2 / QMRV_BITSH / QMRV_RPOS defaults"
[[ "$HARDFAIL" -gt 0 ]] && summary_exit
mkdir -p "$LOGDIR/sass" "$LOGDIR/bins"; pass "logdir_created[$LOGDIR]"
{ echo "=== $REV env (pre) $(date -Is) ==="; nvidia-smi 2>&1; "$NVCC" --version 2>&1; } > "$LOGDIR/00_env_pre.txt" 2>&1

banner "Building"
rm -f "$CU_BIN"; "$NVCC" -O3 -arch="$ARCH" -lineinfo -Xptxas -v -o "$CU_BIN" "$CU_SRC" -lcuda > "$LOGDIR/05_nvcc_${REV}.log" 2>&1
[[ -x "$CU_BIN" ]] && pass "nvcc_build[$CU_BIN]" || { fail "nvcc_build[$CU_BIN]" "$(grep -i error "$LOGDIR/05_nvcc_${REV}.log" | head -3)"; summary_exit; }
"$CUOBJDUMP" -sass "./$CU_BIN" > "$LOGDIR/sass/${CU_BIN}.txt" 2>&1
read -r D_SHA D_REAL <<< "$(sass_stat "$LOGDIR/sass/${CU_BIN}.txt" kernel_qmrv_gpu)"
if [[ "$SASS_CHECK" != "1" ]]; then info "S9" "not checked (SASS_CHECK=$SASS_CHECK): sha $D_SHA real $D_REAL"
elif [[ "$D_SHA" == "$QMRV_SHA_447" && "$D_REAL" == "$QMRV_REAL_447" ]]; then pass "S9_default_qmrv_sass_is_447s (sha $D_SHA, real $D_REAL: the production kernel)"
else fail "S9_default_qmrv_sass_differs_from_447" "sha $D_SHA real $D_REAL, recorded $QMRV_SHA_447 / $QMRV_REAL_447"; summary_exit; fi
D_OPS="$(sass_ops "$LOGDIR/sass/${CU_BIN}.txt" kernel_qmrv_gpu)"; info "V_ops[default]" "$D_OPS"
if [[ -s rev386_validation_helpers.py ]]; then rm -f "$PY_BIN"; "$CODON" build -release "$PY_SRC" > "$LOGDIR/06_codon_${REV}.log" 2>&1
  [[ -x "$PY_BIN" ]] && pass "CB_codon_build[$PY_BIN]" || fail "CB_codon_build" "$(tail -2 "$LOGDIR/06_codon_${REV}.log")"
else info "CB_codon_build" "skipped (rev386_validation_helpers.py not here)"; fi

banner "Variant builds: $VARIANTS | $MEAS"
BUILT=""; MBUILT=""
for v in $VARIANTS $MEAS; do
  VB="${CU_BIN}_$v"; rm -f "$VB"; "$NVCC" -O3 -arch="$ARCH" -lineinfo -Xptxas -v $(vflags "$v") -o "$VB" "$CU_SRC" -lcuda > "$LOGDIR/05_nvcc_${REV}_$v.log" 2>&1
  if [[ ! -x "$VB" ]]; then fail "V_build[$VB]" "$(grep -i error "$LOGDIR/05_nvcc_${REV}_$v.log" | head -2)"; continue; fi
  "$CUOBJDUMP" -sass "./$VB" > "$LOGDIR/sass/${VB}.txt" 2>&1
  read -r V_SHA V_REAL <<< "$(sass_stat "$LOGDIR/sass/${VB}.txt" kernel_qmrv_gpu)"
  [[ "$V_REAL" == "-1" ]] && { fail "V_sass[$v]" "kernel_qmrv_gpu not found in the SASS dump"; continue; }
  V_OPS="$(sass_ops "$LOGDIR/sass/${VB}.txt" kernel_qmrv_gpu)"
  FR="$(grep -A2 'Function properties for _Z15kernel_qmrv_gpu' "$LOGDIR/05_nvcc_${REV}_$v.log" | tr '\n' ' ' | grep -o '[0-9]* bytes stack frame, [0-9]* bytes spill stores.*Used [0-9]* registers' | sed 's/, [0-9]* bytes spill loads ptxas info *: /, /')"
  pass "V_build[$VB] $(vflags "$v") : $V_REAL real instructions (447: $D_REAL), sha $V_SHA, $FR"
  FB="$(echo "$FR" | grep -o '^[0-9]*')"
  info "V_frame[$v]" "${FB:-?} B (447: 112 B)"
  info "V_ops_delta[$v]" "$(ops_delta "$D_OPS" "$V_OPS")   (the whole kernel, static: what nvcc made of the source)"
  read -r Q_SHA _ <<< "$(sass_stat "$LOGDIR/sass/${VB}.txt" kernel_queue_gpu)"; read -r Q0 _ <<< "$(sass_stat "$LOGDIR/sass/${CU_BIN}.txt" kernel_queue_gpu)"
  [[ "$Q_SHA" == "$Q0" ]] && pass "V_other_kernels_untouched[$v]" || fail "V_other_kernels_untouched[$v]" "kernel_queue_gpu differs"
  if [[ "$V_SHA" == "$D_SHA" ]]; then info "V_same_as_default[$v]" "nvcc gave the default kernel: nothing to measure"
  elif [[ " $MEAS " == *" $v "* ]]; then MBUILT="$MBUILT $v"; else BUILT="$BUILT $v"; fi
done

if [[ "$Y2" == "1" ]]; then
  banner "Y2: CPU, every variant == the default per record (first $Y2_RECORDS records of N=21)"
  gcc -O2 -fopenmp -x c -o "$LOGDIR/bins/cpu_d" "$CU_SRC" -lm > "$LOGDIR/07_gcc.log" 2>&1
  NQ_LOGIC=qmrv "$LOGDIR/bins/cpu_d" 21 "$INP21" "$LOGDIR/bins/y_d.bin" "$Y2_RECORDS" > "$LOGDIR/y2_d.log" 2>&1
  [[ -s "$LOGDIR/bins/y_d.bin" ]] || { fail "Y2_default_run" "no output ($LOGDIR/y2_d.log)"; summary_exit; }
  for v in $VARIANTS $MEAS; do
    gcc -O2 -fopenmp -x c $(vflags "$v") -o "$LOGDIR/bins/cpu_$v" "$CU_SRC" -lm >> "$LOGDIR/07_gcc.log" 2>&1
    NQ_LOGIC=qmrv "$LOGDIR/bins/cpu_$v" 21 "$INP21" "$LOGDIR/bins/y_$v.bin" "$Y2_RECORDS" > "$LOGDIR/y2_$v.log" 2>&1
    if [[ -s "$LOGDIR/bins/y_$v.bin" ]] && cmp -s "$LOGDIR/bins/y_d.bin" "$LOGDIR/bins/y_$v.bin"; then pass "Y2_cpu_${v}_equals_default_per_record (total_sum=$(field "$LOGDIR/y2_$v.log" total_sum))"
    else fail "Y2_cpu_${v}_vs_default" "the per-record outputs differ ($LOGDIR/y2_$v.log)"; summary_exit; fi
  done
else info "Y2" "left out (Y2=0)"; fi

if [[ "$GPU" != "1" ]]; then info "GPU" "GPU=0: stopping after the builds and the counts"; summary_exit; fi
banner "Cells (N=21, 64x1120)"
apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr -d ' ')"; [[ -z "$apps" ]] || { fail "G_gpu_empty_before" "compute process(es) present: $apps"; summary_exit; }
echo "time,sm_mhz,mem_mhz,power_w,temp_c,util_pct" > "$LOGDIR/clk.tsv"
( while true; do nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader,nounits 2>/dev/null; sleep "$CLK_INTERVAL"; done ) >> "$LOGDIR/clk.tsv" 2>/dev/null &
CLK_PID=$!
printf 'cell\tN\tbinary\tkernel_ms\ttotal_sum\tresults_sha\tstart\n' > "$TSV"
declare -A KMS
cell() { # name N binary input oracle sha
  local out="/tmp/${REV}_$1_results.bin" log="$LOGDIR/cell_$1.log" st; st="$(date -Is)"; rm -f "$out"
  env $ENVP "./$3" "$2" "$4" "$out" "$5" > "$log" 2>&1; local rc=$?
  local k t s; k="$(field "$log" kernel_ms)"; t="$(field "$log" total_sum)"; s="$(sha256sum "$out" 2>/dev/null | cut -c1-16)"; rm -f "$out"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$k" "$t" "$s" "$st" >> "$TSV"
  if [[ "$rc" == "0" && "$t" == "$5" && "$s" == "$6" ]] && grep -q '\[gpu-run-correctness\] MATCH' "$log" && grep -q 'qmrv_posb=1' "$log"; then KMS[$1]="$k"; pass "cell_$1 kernel_ms=$k oracle MATCH, results sha $s"
  else fail "cell_$1" "rc=$rc total=$t (oracle $5) sha=$s (expected $6) -- $log"; summary_exit; fi
}
cell A21 21 "$CU_BIN" "$INP21" "$ORACLE21" "$SHA21"
for v in $BUILT; do cell "${v}21" 21 "${CU_BIN}_$v" "$INP21" "$ORACLE21" "$SHA21"; done
cell A21b 21 "$CU_BIN" "$INP21" "$ORACLE21" "$SHA21"
for v in $BUILT; do cell "${v}21b" 21 "${CU_BIN}_$v" "$INP21" "$ORACLE21" "$SHA21"; done
for v in $MBUILT; do cell "${v}21" 21 "${CU_BIN}_$v" "$INP21" "$ORACLE21" "$SHA21"; done
A="${KMS[A21]}"; info "A21" "$A ms = $(ratio "$A" "$G21_447") x 447's G21; A21b = $(ratio "${KMS[A21b]}" "$A") x A21 (the width of a repeat)"
BEST=""; BESTR=9
for v in $BUILT; do
  r1="$(ratio "${KMS[${v}21]}" "$A")"; r2="$(ratio "${KMS[${v}21b]}" "${KMS[A21b]}")"
  info "ratio[$v]" "$r1 x A21 ; second pair $r2 x A21b"
  if le "$r1" "$BESTR"; then BESTR="$r1"; BEST="$v"; fi
done
for v in $MBUILT; do info "ratio[$v]" "$(ratio "${KMS[${v}21]}" "$A") x A21 (measurement)"; done
if [[ " $BUILT " == *" tb "* ]]; then r="$(ratio "${KMS[tb21]}" "$A")"
  if band "$r" 0.955 0.985; then pass "P1_tb_in_band ($r, registered 0.955 .. 0.985)"; elif le 1.000 "$r"; then fail "P1_REFUTED_tb" "$r >= 1.000"; else info "P1" "tb = $r, outside 0.955 .. 0.985 but not refuted"; fi; fi
pm() { local v="$1" lab="$2" r; [[ " $MBUILT " == *" $v "* ]] || return 0; r="$(ratio "${KMS[${v}21]}" "$A")"
  if le 2.0 "$r"; then pass "${lab}_${v}_ge_2x ($r)"; elif le "$r" 1.5; then fail "${lab}_REFUTED_${v}" "$r < 1.5 x: this form of the save is cheap"; else info "$lab" "$v = $r, between 1.5 and 2.0"; fi; }
pm k32 P2; pm kf P3

banner "Verdict"
if [[ -n "$BEST" ]] && le "$BESTR" 0.97; then
  info "N21" "best variant $BEST = $BESTR x A21 (<= 0.97)"
  if [[ -n "$INP22" && "$N22" != "0" ]]; then
    cell "${BEST}22" 22 "${CU_BIN}_$BEST" "$INP22" "$ORACLE22" "$SHA22"; R22="$(ratio "${KMS[${BEST}22]}" "$G22_447")"
    if le "$R22" 0.97; then info "ADOPTION" "RULE MET: $BEST is $BESTR at N=21 and $R22 x 447 at N=22 -> 452 makes it the default"
    else info "ADOPTION" "not met: $BEST is $R22 x 447 at N=22 (> 0.97). 447 stays the production"; fi
  else info "ADOPTION" "N=22 not run (input missing or N22=0): no verdict. 447 stays the production"; fi
else
  info "ADOPTION" "not met: best variant ${BEST:-none} = $BESTR x A21 (> 0.97). 447 stays the production"
  [[ -n "$BEST" ]] && le "$BESTR" 0.99 && info "NOTE" "$BEST is a real but small piece (<= 0.99): keep the switch for stacking with the next change"
fi
summary_exit
