#!/usr/bin/env bash
# 458_validate.sh -- MEASUREMENT: one trip of 457's kernel under ncu. No code change; the default build is 457's kernel (production).
#   r2 (2026-12-08 12:03): the static gate py_revision_note_present asked for a line starting with "## 458"; it stopped on a .py
#   whose docstring had been edited. It now accepts 458 named anywhere before "import gpu". Nothing else is changed.
#
#   Two kernels from 458_kernel_maxd16.cu:
#     d   (no flag)        457's kernel = 455's b (SASS sha 3b6358fad516d7c9, 671)                                         HARD
#     p   -DQMRV_FSC=0     456's kernel = 455's p (SASS sha f1c8210d933c0cbb, 638)                                         HARD
#   G520: ./458Py_kernel_maxd16_final -g 5 20: N=6 .. 20 ok; N=19 / 20 the oracle, MATCH, qmrv_fsc=3, and the results.bin
#         of 456's night run (78028c62 / 03032c68: b's records == p's at N=19 / 20 too)                                    HARD
#   A21 / P21: d, p on the whole N=21 input at 64 x 1120: the oracle, MATCH, production's results.bin                      HARD
#   The slice: every EVERY-th record of the N=21 input (default 8: 253,161 records; 453's slice).
#   Plain cells: d, p, d, p at 64 x 1120. Every total equals the first one                                                HARD
#   ncu W_*: d, p at 64 x 1120, helper as production: scheduler, warp states, memory, compute, occupancy.
#   ncu S_*: d, then p, at 64 x 1120, no helper: SourceCounters (per instruction). Slow; a timeout is INFO.
#   An ncu cell that fails or runs out of time is INFO. The tables are read on Claude's side from the tarball.
#
#   PRE-REGISTERED:
#     P1  on the slice d is 0.98 .. 1.03 x p (means of the two cells each; N=21 whole: 1.008).   Outside: INFO.
#     Read from the ncu tables on Claude's side: P2 d executes 0.97 .. 1.03 x p's warp instructions; P3 d and p run
#     18.5 .. 21.5 of 32 lanes an instruction (447's: 19.59); P4 a warp trip is 250 .. 285 instructions in p, 295 .. 325 in d.
#
# Run:  bash 458_validate.sh 2>&1 | tee 458_validate_stdout.log     (40 .. 70 minutes: the two S cells may each run into
#       NCU_TIMEOUT=25m).  NS=0 leaves the S cells out (about 15 minutes); NW=0 the W cells; G520=0 the -g 5 20 run;
#       GPU=0 stops after the builds.
set -u
REV=458
CU_SRC="${REV}_kernel_maxd16.cu"; PY_SRC="${REV}Py_kernel_maxd16_final.py"; CU_BIN="${REV}_kernel_maxd16"; PY_BIN="${REV}Py_kernel_maxd16_final"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"; CUOBJDUMP="${CUOBJDUMP:-/usr/local/cuda/bin/cuobjdump}"; CODON="${CODON:-codon}"; ARCH="${ARCH:-sm_86}"
GPU="${GPU:-1}"; SASS_CHECK="${SASS_CHECK:-1}"; G520="${G520:-1}"; FULL21="${FULL21:-1}"; CLK_INTERVAL="${CLK_INTERVAL:-1}"
EVERY="${EVERY:-8}"; REPS="${REPS:-2}"; NCU_TIMEOUT="${NCU_TIMEOUT:-25m}"; NCU="${NCU:-$(command -v ncu 2>/dev/null || echo /usr/local/cuda/bin/ncu)}"; NW="${NW:-1}"; NS="${NS:-1}"
W_SECTIONS="${W_SECTIONS:-SchedulerStats WarpStateStats InstructionStats MemoryWorkloadAnalysis ComputeWorkloadAnalysis Occupancy LaunchStats}"
S_SECTIONS="${S_SECTIONS:-SourceCounters InstructionStats WarpStateStats}"
P_FLAGS="-DQMRV_FSC=0"; OLD_FLAGS="-DQMRV_PB=0 -DQMRV_FSC=0"
QMRV_SHA_B=3b6358fad516d7c9; QMRV_REAL_B=671; PP_SHA_B=55ce75fbe6ddadab
QMRV_SHA_P=f1c8210d933c0cbb; QMRV_REAL_P=638; PP_SHA_P=4986b76340ce5385
PP_SHA_452=480b4248e77204dc
declare -A ORACLE=([19]=4968057848 [20]=39029188884 [21]=314666222712)
declare -A PROD=([19]=493.266 [20]=3587.912 [21]=28099.406)
declare -A BINSHA=([19]="${SHA19:-78028c62}" [20]="${SHA20:-03032c68}" [21]="${SHA21:-aaee8e89}")
P21_456=27880.740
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

banner "458: static"
for f in "$CU_SRC" "$PY_SRC"; do [[ -s "$f" ]] && pass "file_present[$f]" || { fail "file_present[$f]" "missing"; summary_exit; }; done
INP21="$(locate "$IN21_NAME")"
[[ -n "$INP21" ]] && pass "input_located[N=21] $INP21" || { fail "input_located[N=21]" "$IN21_NAME not found"; summary_exit; }
grep -q '^REV_TAG:str="458"' "$PY_SRC" && pass "source_rev_tag_is_458" || fail "source_rev_tag_is_458" "REV_TAG is not 458"
grep -q 'CRunnerEntry(17,"./458_kernel_maxd16","NQ_BLOCK=64 NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 "' "$PY_SRC" && pass "source_table_entry_458_binary" || fail "source_table_entry_458_binary" "the maxd17 entry does not name ./458_kernel_maxd16"
# r2: the note is looked for anywhere in the text before "import gpu" (the docstrings), whatever its heading or layout: Suzuki edits them.
awk '/^import gpu$/{exit} {print}' "$PY_SRC" | grep -q '458' && pass "py_revision_note_present (458 is named in the docstrings)" || fail "py_revision_note_present" "the text before 'import gpu' does not name 458"
grep -q 'rev458' "$CU_SRC" && pass "cu_header_note_present" || fail "cu_header_note_present" "no rev458 note"
ppsha() { gcc -E -P -x c "$@" "$CU_SRC" 2>/dev/null | awk '/^static uint64_t process_queue_mrv\(/{f=1} f{print} f&&/^}/{exit}' | sha256sum | cut -c1-16; }
PB="$(ppsha)"; PP="$(ppsha $P_FLAGS)"; PO="$(ppsha $OLD_FLAGS)"
[[ "$PB" == "$PP_SHA_B" ]] && pass "cu_default_search_text_is_457s (sha $PB)" || { fail "cu_default_search_text_is_457s" "sha $PB, 457 is $PP_SHA_B"; summary_exit; }
[[ "$PP" == "$PP_SHA_P" ]] && pass "cu_FSC0_search_text_is_456s (sha $PP)" || { fail "cu_FSC0_search_text_is_456s" "sha $PP, 456 is $PP_SHA_P"; summary_exit; }
[[ "$PO" == "$PP_SHA_452" ]] && pass "cu_PB0_FSC0_search_text_is_452s (sha $PO)" || { fail "cu_PB0_FSC0_search_text_is_452s" "sha $PO, 452 is $PP_SHA_452"; summary_exit; }
grep -q '^#define QMRV_PB 1 ' "$CU_SRC" && grep -q '^#define QMRV_FSC 3 ' "$CU_SRC" && pass "cu_defaults_are_PB_1_FSC_3" || fail "cu_defaults_are_PB_1_FSC_3" "the default of QMRV_PB / QMRV_FSC"
[[ "$HARDFAIL" -gt 0 ]] && summary_exit
mkdir -p "$LOGDIR/sass" "$LOGDIR/bins" "$LOGDIR/ncu"; pass "logdir_created[$LOGDIR]"
{ echo "=== $REV env (pre) $(date -Is) ==="; nvidia-smi 2>&1; "$NVCC" --version 2>&1; "$NCU" --version 2>&1 | head -3; } > "$LOGDIR/00_env_pre.txt" 2>&1

banner "Building"
frame_of() { grep -A2 'Function properties for _Z15kernel_qmrv_gpu' "$1" | tr '\n' ' ' | grep -o '[0-9]* bytes stack frame, [0-9]* bytes spill stores.*Used [0-9]* registers' | sed 's/, [0-9]* bytes spill loads ptxas info *: /, /'; }
vbin() { [[ "$1" == "d" ]] && echo "$CU_BIN" || echo "${CU_BIN}_$1"; }
rm -f "$CU_BIN"; "$NVCC" -O3 -arch="$ARCH" -lineinfo -Xptxas -v -o "$CU_BIN" "$CU_SRC" -lcuda > "$LOGDIR/05_nvcc_${REV}.log" 2>&1
[[ -x "$CU_BIN" ]] && pass "nvcc_build[$CU_BIN]" || { fail "nvcc_build[$CU_BIN]" "$(grep -i error "$LOGDIR/05_nvcc_${REV}.log" | head -3)"; summary_exit; }
"$CUOBJDUMP" -sass "./$CU_BIN" > "$LOGDIR/sass/${CU_BIN}.txt" 2>&1
read -r D_SHA D_REAL <<< "$(sass_stat "$LOGDIR/sass/${CU_BIN}.txt" kernel_qmrv_gpu)"
FR="$(frame_of "$LOGDIR/05_nvcc_${REV}.log")"
if [[ "$SASS_CHECK" != "1" ]]; then info "S9" "not checked (SASS_CHECK=$SASS_CHECK): sha $D_SHA real $D_REAL; $FR"
elif [[ "$D_SHA" == "$QMRV_SHA_B" && "$D_REAL" == "$QMRV_REAL_B" ]]; then pass "S9_default_qmrv_sass_is_457s (sha $D_SHA, real $D_REAL: the production kernel; $FR)"
else fail "S9_default_qmrv_sass_differs_from_457" "sha $D_SHA real $D_REAL, recorded $QMRV_SHA_B / $QMRV_REAL_B ($FR)"; summary_exit; fi
PBIN="$(vbin p)"; rm -f "$PBIN"; "$NVCC" -O3 -arch="$ARCH" -lineinfo -Xptxas -v $P_FLAGS -o "$PBIN" "$CU_SRC" -lcuda > "$LOGDIR/05_nvcc_${REV}_p.log" 2>&1
[[ -x "$PBIN" ]] || { fail "S10_nvcc_build" "$(grep -i error "$LOGDIR/05_nvcc_${REV}_p.log" | head -3)"; summary_exit; }
"$CUOBJDUMP" -sass "./$PBIN" > "$LOGDIR/sass/${PBIN}.txt" 2>&1
read -r O_SHA O_REAL <<< "$(sass_stat "$LOGDIR/sass/${PBIN}.txt" kernel_qmrv_gpu)"
if [[ "$SASS_CHECK" != "1" ]]; then info "S10" "not checked"
elif [[ "$O_SHA" == "$QMRV_SHA_P" && "$O_REAL" == "$QMRV_REAL_P" ]]; then pass "S10_p_build_is_456s_kernel (sha $O_SHA, real $O_REAL; $(frame_of "$LOGDIR/05_nvcc_${REV}_p.log"))"
else fail "S10_p_build_differs_from_456" "sha $O_SHA real $O_REAL, recorded $QMRV_SHA_P / $QMRV_REAL_P"; summary_exit; fi
info "static_ops" "d: $(sass_ops "$LOGDIR/sass/${CU_BIN}.txt" kernel_qmrv_gpu)"
info "static_ops" "p: $(sass_ops "$LOGDIR/sass/${PBIN}.txt" kernel_qmrv_gpu)"
info "static_ops" "d - p: $(ops_delta "$(sass_ops "$LOGDIR/sass/${PBIN}.txt" kernel_qmrv_gpu)" "$(sass_ops "$LOGDIR/sass/${CU_BIN}.txt" kernel_qmrv_gpu)")"
if [[ -s rev386_validation_helpers.py ]]; then rm -f "$PY_BIN"; "$CODON" build -release "$PY_SRC" > "$LOGDIR/06_codon_${REV}.log" 2>&1
  [[ -x "$PY_BIN" ]] && pass "CB_codon_build[$PY_BIN]" || fail "CB_codon_build" "$(tail -2 "$LOGDIR/06_codon_${REV}.log")"
else info "CB_codon_build" "skipped (rev386_validation_helpers.py not here): no G520"; G520=0; fi
[[ "$HARDFAIL" -gt 0 ]] && summary_exit
if [[ "$GPU" != "1" ]]; then info "GPU" "GPU=0: stopping after the builds"; summary_exit; fi

printf 'cell\tbinary\tinput\tkernel_ms\ttotal_sum\tresults_sha\tpower_w\tsm_mhz\tnote\n' > "$TSV"
gpu_empty() { local apps; apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr -d ' ')"; [[ -z "$apps" ]] || { fail "$1_gpu_empty_before" "compute process(es) present: $apps"; return 1; }; }
LOGIC_RE='\[gpu-logic\].*logic=qmrv .*qmrv_poploop=2 .*qmrv_idem=1 qmrv_noundo=1 qmrv_twocf=1 .*qmrv_posb=1 qmrv_slk=0 qmrv_pb=1 qmrv_fsc='

if [[ "$G520" == "1" && -x "$PY_BIN" ]]; then
  banner "G520: ./$PY_BIN -g 5 20   (N=19 / 20 on this kernel)"
  if gpu_empty G520; then
    CL="${REV}_crunner_logs"; [[ -d "$CL" ]] && mv "$CL" "${CL}.before_${TS}"
    touch "$LOGDIR/.g_start"
    "./$PY_BIN" -g 5 20 > "$LOGDIR/g520_stdout.log" 2>&1; G_RC=$?
    cp -rp "$CL" "$LOGDIR/" 2>/dev/null || true
    grep -E '^ *[0-9]+:' "$LOGDIR/g520_stdout.log" | sed 's/^/      /'
    okrows="$(grep -cE '^ *([6-9]|1[0-9]|20): .* ok$' "$LOGDIR/g520_stdout.log")"
    [[ "$G_RC" == "0" && "$okrows" == "15" ]] && pass "G520_rows_ok (rc 0, N=6 .. 20: 15 rows ok)" || fail "G520_rows" "rc=$G_RC, $okrows of 15 rows ok ($(tail -1 "$LOGDIR/g520_stdout.log" | cut -c1-140))"
    for n in 19 20; do
      lg="$CL/crunner_${CU_BIN}_N${n}.log"; T="G${n}"
      [[ -s "$lg" ]] || { fail "$T" "no $lg"; continue; }
      kms="$(field "$lg" kernel_ms)"; tot="$(field "$lg" total_sum)"; sha="-"
      out="/tmp/crunner_N${n}_results.bin"; [[ -s "$out" && "$out" -nt "$LOGDIR/.g_start" ]] && sha="$(sha256sum "$out" | cut -c1-16)"
      printf '%s\t%s\t%s\t%s\t%s\t%s\t-\t-\t%s x 456\n' "$T" "$CU_BIN" "N=$n" "${kms:-?}" "${tot:-?}" "$sha" "$(ratio "${kms:-0}" "${PROD[$n]}")" >> "$TSV"
      if [[ -n "$kms" && "$tot" == "${ORACLE[$n]}" ]] && grep -q '\[gpu-run-correctness\] MATCH' "$lg" && grep -q "${LOGIC_RE}3" "$lg"; then
        pass "$T [N=$n, pb=1 fsc=3] kernel_ms=$kms total_sum=$tot MATCH = $(ratio "$kms" "${PROD[$n]}") x 456's ${PROD[$n]}"
      else fail "$T" "total_sum=${tot:-?} (oracle ${ORACLE[$n]}), kernel_ms=${kms:-?}, or the log lacks MATCH / qmrv_pb=1 qmrv_fsc=3 ($lg)"; continue; fi
      [[ "${sha:0:8}" == "${BINSHA[$n]}" ]] && pass "${T}_results_sha_is_456s (${sha:0:8}: b's records == p's at N=$n)" || fail "${T}_results_sha" "$sha, 456's night run had ${BINSHA[$n]}"
    done
  fi
else info "G520" "left out"; fi

run_cell() { # TAG VARIANT INPUT N_OR_SLICE(full|slice)
  local tag="$1" v="$2" inp="$3" kind="$4" lg="$LOGDIR/cell_$1.log" out="$LOGDIR/bins/$1_results.bin" bin; bin="$(vbin "$2")"
  local fsc=3; [[ "$v" == "p" ]] && fsc=0
  gpu_empty "$tag" || return 1
  echo "time,sm_mhz,mem_mhz,power_w,temp_c,util_pct" > "$LOGDIR/clk_${tag}.tsv"
  ( while true; do nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader,nounits 2>/dev/null; sleep "$CLK_INTERVAL"; done ) >> "$LOGDIR/clk_${tag}.tsv" 2>/dev/null &
  local clkpid=$! rc
  if [[ "$kind" == "full" ]]; then
    env -u NQ_PAD_MB -u NQ_CARVEOUT -u NQ_EXTRA_CTX -u NQ_LAYOUT -u NQ_REC_OUT NQ_BLOCK=64 NQ_MAX_BLOCKS=1120 NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 \
      timeout --signal=TERM --kill-after=60s 20m "./$bin" 21 "$inp" "$out" "${ORACLE[21]}" > "$lg" 2>&1; rc=$?
  else
    env -u NQ_PAD_MB -u NQ_CARVEOUT -u NQ_EXTRA_CTX -u NQ_LAYOUT -u NQ_REC_OUT NQ_BLOCK=64 NQ_MAX_BLOCKS=1120 NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 \
      timeout --signal=TERM --kill-after=60s 20m "./$bin" 21 "$inp" "$out" > "$lg" 2>&1; rc=$?
  fi
  kill "$clkpid" 2>/dev/null; wait "$clkpid" 2>/dev/null || true
  local kms tot pw mhz sha="-"; kms="$(field "$lg" kernel_ms)"; tot="$(field "$lg" total_sum)"
  [[ -s "$out" ]] && sha="$(sha256sum "$out" | cut -c1-8)"; rm -f "$out"
  read -r pw mhz <<< "$(power_of "$LOGDIR/clk_${tag}.tsv")"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t-\n' "$tag" "$bin" "$kind" "${kms:-?}" "${tot:-?}" "$sha" "$pw" "$mhz" >> "$TSV"
  if ! { [[ "$rc" == "0" && -n "$kms" ]] && grep -q '\[gpu-config\] BLOCK=64 MAX_BLOCKS=1120 ' "$lg" && grep -q "${LOGIC_RE}${fsc}" "$lg"; }; then
    fail "$tag" "rc=$rc kernel_ms=${kms:-?}, or the log lacks 64x1120 / qmrv_pb=1 qmrv_fsc=$fsc ($(tail -1 "$lg" | cut -c1-140))"; return 1; fi
  if [[ "$kind" == "full" ]]; then
    if [[ "$tot" == "${ORACLE[21]}" && "$sha" == "${BINSHA[21]}" ]] && grep -q '\[gpu-run-correctness\] MATCH' "$lg"; then KMS[$tag]="$kms"; pass "$tag [$v, N=21 whole, 64x1120, fsc=$fsc] kernel_ms=$kms total_sum=$tot MATCH, results sha $sha | ${pw} W, SM ${mhz} MHz"
    else fail "$tag" "total_sum=${tot:-?} (oracle ${ORACLE[21]}), results sha $sha (production's ${BINSHA[21]}), or no MATCH"; return 1; fi
  else
    [[ -z "$D_TOT" && -n "$tot" ]] && D_TOT="$tot"
    if [[ -n "$tot" && "$tot" == "$D_TOT" ]]; then KMS[$tag]="$kms"; pass "$tag [$v, the slice, 64x1120, fsc=$fsc] kernel_ms=$kms total_sum=$tot | ${pw} W, SM ${mhz} MHz"
    else fail "$tag" "total_sum=${tot:-?} (the slice's is ${D_TOT:-?})"; return 1; fi
  fi
}
declare -A KMS; D_TOT=""
if [[ "$FULL21" == "1" ]]; then
  banner "A21 / P21: d and p on the whole N=21 input, 64 x 1120"
  run_cell A21 d "$INP21" full || summary_exit
  run_cell P21 p "$INP21" full || summary_exit
  info "A21_vs_production" "$(ratio "${KMS[A21]}" "${PROD[21]}") x 457's ${PROD[21]} ; P21 = $(ratio "${KMS[P21]}" "$P21_456") x 456's $P21_456 ; d / p = $(ratio "${KMS[A21]}" "${KMS[P21]}") (457 / 456 by production values: 1.0078)"
fi

banner "The slice: every ${EVERY}-th record of the N=21 input"
SL="$LOGDIR/bins/slice_N21_every${EVERY}.bin"
python3 - "$INP21" "$SL" "$EVERY" <<'PYEOF'
import sys
src, dst, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
d = open(src, 'rb').read(); n = len(d) // 28
with open(dst, 'wb') as f:
    for i in range(0, n, k): f.write(d[28 * i: 28 * i + 28])
PYEOF
SLN=$(( $(stat -c %s "$SL" 2>/dev/null || echo 0) / 28 )); [[ "$SLN" -gt 0 ]] && pass "slice_built[$SLN records]" || { fail "slice_built" "no slice"; summary_exit; }

banner "Plain cells on the slice: d, p x $REPS at 64 x 1120"
for r in $(seq 1 "$REPS"); do for v in d p; do run_cell "${v}_${r}" "$v" "$SL" slice || summary_exit; done; done
mean_of() { local v="$1" s=0 n=0 r; for r in $(seq 1 "$REPS"); do s="$(awk -v a="$s" -v b="${KMS[${v}_${r}]}" 'BEGIN{printf "%.3f", a+b}')"; n=$((n+1)); done; awk -v s="$s" -v n="$n" 'BEGIN{printf "%.3f", s/n}'; }
MD="$(mean_of d)"; MP="$(mean_of p)"; RS="$(ratio "$MD" "$MP")"
info "slice" "d $MD ms, p $MP ms (means of $REPS); 8 x d = $(awk -v a="$MD" -v e="$EVERY" 'BEGIN{printf "%.0f", a*e}') ms against the whole input's ${KMS[A21]:-?} ms (the slice has a longer tail: 3.5 records a thread)"
if band "$RS" 0.98 1.03; then pass "P1_slice_d_over_p_in_band ($RS, registered 0.98 .. 1.03)"; else info "P1_outside_statement" "d = $RS x p on the slice (registered 0.98 .. 1.03)"; fi

if [[ "$NW" != "1" && "$NS" != "1" ]]; then info "ncu" "left out (NW=0 NS=0)"; summary_exit; fi
if sudo -n true 2>/dev/null; then pass "sudo_n_true (ncu runs as root here)"; else info "sudo_n_true" "sudo -n does not work: run 'sudo true' once in this shell and start again for the ncu cells"; summary_exit; fi
if [[ -x "$NCU" ]] || command -v "$NCU" >/dev/null 2>&1; then pass "ncu_found[$NCU] $("$NCU" --version 2>&1 | grep -io 'version [0-9.]*' | head -1)"; else info "ncu_found" "no ncu at '$NCU' (set NCU=/path/to/ncu)"; summary_exit; fi
NCU="$(command -v "$NCU" 2>/dev/null || echo "$NCU")"
ncu_cell() { # TAG VARIANT HELPER "SECTIONS" SOURCE(0/1)
  local tag="$1" v="$2" helper="$3" secs="$4" lg="$LOGDIR/ncu/${1}_run.log" rep="$LOGDIR/ncu/${REV}_$1" out="$LOGDIR/bins/$1_results.bin" s args=() bin; bin="$(vbin "$2")"
  gpu_empty "$tag" || return 1
  for s in $secs; do args+=(--section "$s"); done
  local t0; t0=$(date +%s)
  sudo -n env NQ_BLOCK=64 NQ_MAX_BLOCKS=1120 NQ_LOGIC=qmrv NQ_HELPER_CTX="$helper" NQ_HELPER_MB=128 \
    timeout --signal=TERM --kill-after=60s "$NCU_TIMEOUT" "$NCU" --launch-count 1 "${args[@]}" -f -o "$rep" "./$bin" 21 "$SL" "$out" > "$lg" 2>&1; local rc=$?
  local wall=$(( $(date +%s) - t0 )) tot; tot="$(field "$lg" total_sum)"
  sudo -n rm -f "$out" 2>/dev/null
  printf '%s\t%s\tslice\t%s\t%s\t-\t-\t-\tncu helper=%s %s s\n' "$tag" "$bin" "$(field "$lg" kernel_ms)" "${tot:-?}" "$helper" "$wall" >> "$TSV"
  if [[ "$rc" != "0" || ! -s "$rep.ncu-rep" ]]; then info "${tag}_ncu_did_not_finish" "rc=$rc after ${wall} s ($(grep -m1 -i 'error' "$lg" | cut -c1-160)$([[ "$rc" == "124" ]] && echo " TIMEOUT $NCU_TIMEOUT"))"; return 1; fi
  if [[ "$tot" != "$D_TOT" ]]; then fail "${tag}_total_under_ncu" "total_sum=${tot:-?}, the slice's is $D_TOT"; return 1; fi
  pass "$tag [ncu, $v, 64x1120, helper=$helper, ${wall} s] total_sum == the plain run's; report $(stat -c %s "$rep.ncu-rep") bytes"
  sudo -n chown "$(id -u):$(id -g)" "$rep.ncu-rep" "$lg" 2>/dev/null || true
  "$NCU" --import "$rep.ncu-rep" --print-details all > "$LOGDIR/ncu/${tag}_details.txt" 2>&1
  "$NCU" --import "$rep.ncu-rep" --page raw --csv > "$LOGDIR/ncu/${tag}_raw.csv" 2>&1
  if [[ "${5:-0}" == "1" ]]; then
    "$NCU" --import "$rep.ncu-rep" --page source --csv > "$LOGDIR/ncu/${tag}_source.csv" 2>&1
    "$NCU" --import "$rep.ncu-rep" --page source --print-source cuda,sass --csv > "$LOGDIR/ncu/${tag}_source_cuda_sass.csv" 2>&1
  fi
  return 0
}
if [[ "$NW" == "1" ]]; then
  banner "ncu W: d, p at 64x1120, helper as production. Sections: $W_SECTIONS"
  for v in d p; do
    hf="$HARDFAIL"; ncu_cell "W_$v" "$v" 1 "$W_SECTIONS" 0 || { [[ "$HARDFAIL" -eq "$hf" ]] && { info "W_${v}_retry" "once more without the helper context"; ncu_cell "W_$v" "$v" 0 "$W_SECTIONS" 0; }; }
    [[ -s "$LOGDIR/ncu/W_${v}_details.txt" ]] && { echo "      --- $v ---"; grep -iE 'Eligible|Issued Warp|Stall|Local Load|Local Store|Hit Rate|L1|L2|Mem Busy|Max Bandwidth|Pipe|ALU|LSU|Executed Ipc|Executed Instructions|Avg\. Threads|Throttle' "$LOGDIR/ncu/W_${v}_details.txt" | sed 's/^ */      /' | head -44; }
  done
fi
if [[ "$NS" == "1" ]]; then
  banner "ncu S: d, then p, at 64x1120, no helper, per instruction. Sections: $S_SECTIONS"
  for v in d p; do ncu_cell "S_$v" "$v" 0 "$S_SECTIONS" 1 || true; done
fi
info "ADOPTION" "none here: 458 is a measurement. 457 stays the production"
summary_exit
