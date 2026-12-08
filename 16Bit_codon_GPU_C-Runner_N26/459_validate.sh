#!/usr/bin/env bash
# 459_validate.sh -- TRIAL: the launch shape again. No code change; the default build is 457's kernel (production). The cells
#   run that one binary directly on the whole N=21 input with NQ_BLOCK=64 and NQ_MAX_BLOCKS = 1120 / 1200 / 1280.
#   r2 (2026-12-08 13:40): r1 stopped at the first 64 x 1200 cell on a gate that was wrong, not on the run (the oracle and MATCH
#   held). results.bin is NOT per record: the runner folds the per-record results into one sum a thread of the launch
#   (h_results[i % stride], stride = BLOCK x MAX_BLOCKS) and writes stride entries, so its sha belongs to ONE shape. r2 asks
#   production's results.bin sha of the 64 x 1120 cells only, and compares what does not depend on the shape: the per-record
#   file (NQ_REC_OUT) of every cell must be the first cell's. New cell R21p: the -DQMRV_FSC=0 build (456's kernel) at
#   64 x 1120 -- its per-record file must be the default's too (b == p on every record of N=21, not on the folded sums only).
#
#   ORDER: static -> nvcc default (S9: == 457's binary) -> codon (the .py is carried, not run) -> W0 (64 x 1120, warm-up, not
#   counted) -> REPS rounds of the SHAPES in order -> the means -> if the line is met at N=21: the fastest shape at N=22.
#
#   HARD: S9, S10; every cell the oracle, MATCH, the first cell's per-record file, its MAX_BLOCKS in the [gpu-config] line,
#       the logic line, 96 B; the 64 x 1120 cells production's results.bin as well; R21p as said above.
#   REGISTERED: P1 64 x 1280 is 0.960 .. 1.010 x 64 x 1120 (means); P2 64 x 1200 lies between the two (+- 0.5 %);
#       P3 64 x 1280 draws at least 1 W more than 64 x 1120.   Outside: INFO.
#   ADOPTION: all HARD; the fastest shape <= 0.97 x 64 x 1120 at N=21, and then <= 0.97 x 457's 238,636.844 ms at N=22
#       -> 460 makes it the default and runs -g 21 23. Otherwise the shape stays 64 x 1120 (the axis is closed for this kernel).
#
# Run:  bash 459_validate.sh 2>&1 | tee 459_validate_stdout.log     (about 7 minutes: builds 2, cells 4; with the N=22 cell 11.
#       GPU=0 stops after the builds.  SHAPES="1120 1200 1280" REPS=2 change the cells; the first shape is the base.)
set -u
REV=459
CU_SRC="${REV}_kernel_maxd16.cu"; PY_SRC="${REV}Py_kernel_maxd16_final.py"; CU_BIN="${REV}_kernel_maxd16"; PY_BIN="${REV}Py_kernel_maxd16_final"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"; CUOBJDUMP="${CUOBJDUMP:-/usr/local/cuda/bin/cuobjdump}"; CODON="${CODON:-codon}"; ARCH="${ARCH:-sm_86}"
GPU="${GPU:-1}"; SASS_CHECK="${SASS_CHECK:-1}"; CLK_INTERVAL="${CLK_INTERVAL:-1}"; N22="${N22:-auto}"
SHAPES="${SHAPES:-1120 1200 1280}"; REPS="${REPS:-2}"; ADOPT="${ADOPT:-0.97}"
P_FLAGS="-DQMRV_FSC=0"; OLD_FLAGS="-DQMRV_PB=0 -DQMRV_FSC=0"
QMRV_SHA_B=3b6358fad516d7c9; QMRV_REAL_B=671; PP_SHA_B=55ce75fbe6ddadab; PP_SHA_P=4986b76340ce5385; PP_SHA_452=480b4248e77204dc
QMRV_SHA_P=f1c8210d933c0cbb; QMRV_REAL_P=638; R21P="${R21P:-1}"; PROD_SHAPE=1120
declare -A ORACLE=([21]=314666222712 [22]=2691008701644)
declare -A PROD=([21]=28099.406 [22]=238636.844)
declare -A BINSHA=([21]="${SHA21:-aaee8e89}" [22]="${SHA22:-756cffdf}")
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

banner "459: static   (shapes: 64 x { $SHAPES }, $REPS rounds; the line: <= $ADOPT x the first shape)"
for f in "$CU_SRC" "$PY_SRC"; do [[ -s "$f" ]] && pass "file_present[$f]" || { fail "file_present[$f]" "missing"; summary_exit; }; done
declare -A INP
INP[21]="$(locate "${IN[21]}")"
[[ -n "${INP[21]}" ]] && pass "input_located[N=21] ${INP[21]}" || { fail "input_located[N=21]" "${IN[21]} not found"; summary_exit; }
grep -q '^REV_TAG:str="459"' "$PY_SRC" && pass "source_rev_tag_is_459" || fail "source_rev_tag_is_459" "REV_TAG is not 459"
grep -q 'CRunnerEntry(17,"./459_kernel_maxd16","NQ_BLOCK=64 NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 "' "$PY_SRC" && pass "source_table_entry_459_binary" || fail "source_table_entry_459_binary" "the maxd17 entry does not name ./459_kernel_maxd16"
grep -q '^A10G_FINAL_DEFAULT_MAX_BLOCKS:int=1120 ' "$PY_SRC" && pass "py_default_shape_is_still_1120" || fail "py_default_shape_is_still_1120" "A10G_FINAL_DEFAULT_MAX_BLOCKS is not 1120"
# the note is looked for anywhere in the text before "import gpu" (the docstrings), whatever its heading or layout: Suzuki edits them.
awk '/^import gpu$/{exit} {print}' "$PY_SRC" | grep -q '459' && pass "py_revision_note_present (459 is named in the docstrings)" || fail "py_revision_note_present" "the text before 'import gpu' does not name 459"
grep -q 'rev459' "$CU_SRC" && pass "cu_header_note_present" || fail "cu_header_note_present" "no rev459 note"
ppsha() { gcc -E -P -x c "$@" "$CU_SRC" 2>/dev/null | awk '/^static uint64_t process_queue_mrv\(/{f=1} f{print} f&&/^}/{exit}' | sha256sum | cut -c1-16; }
PB="$(ppsha)"; PP="$(ppsha $P_FLAGS)"; PO="$(ppsha $OLD_FLAGS)"
[[ "$PB" == "$PP_SHA_B" ]] && pass "cu_default_search_text_is_457s (sha $PB)" || { fail "cu_default_search_text_is_457s" "sha $PB, 457 is $PP_SHA_B"; summary_exit; }
[[ "$PP" == "$PP_SHA_P" ]] && pass "cu_FSC0_search_text_is_456s (sha $PP)" || { fail "cu_FSC0_search_text_is_456s" "sha $PP, 456 is $PP_SHA_P"; summary_exit; }
[[ "$PO" == "$PP_SHA_452" ]] && pass "cu_PB0_FSC0_search_text_is_452s (sha $PO)" || { fail "cu_PB0_FSC0_search_text_is_452s" "sha $PO, 452 is $PP_SHA_452"; summary_exit; }
grep -q '^#define QMRV_PB 1 ' "$CU_SRC" && grep -q '^#define QMRV_FSC 3 ' "$CU_SRC" && pass "cu_defaults_are_PB_1_FSC_3" || fail "cu_defaults_are_PB_1_FSC_3" "the default of QMRV_PB / QMRV_FSC"
[[ "$HARDFAIL" -gt 0 ]] && summary_exit
BASE="${SHAPES%% *}"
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
elif [[ "$D_SHA" == "$QMRV_SHA_B" && "$D_REAL" == "$QMRV_REAL_B" ]]; then pass "S9_default_qmrv_sass_is_457s (sha $D_SHA, real $D_REAL: the production kernel; $FR)"
else fail "S9_default_qmrv_sass_differs_from_457" "sha $D_SHA real $D_REAL, recorded $QMRV_SHA_B / $QMRV_REAL_B ($FR)"; summary_exit; fi
PBIN="${CU_BIN}_p"; rm -f "$PBIN"
if [[ "$R21P" == "1" ]]; then
  "$NVCC" -O3 -arch="$ARCH" -lineinfo -Xptxas -v $P_FLAGS -o "$PBIN" "$CU_SRC" -lcuda > "$LOGDIR/05_nvcc_${REV}_p.log" 2>&1
  [[ -x "$PBIN" ]] || { fail "S10_nvcc_build" "$(grep -i error "$LOGDIR/05_nvcc_${REV}_p.log" | head -3)"; summary_exit; }
  "$CUOBJDUMP" -sass "./$PBIN" > "$LOGDIR/sass/${PBIN}.txt" 2>&1
  read -r O_SHA O_REAL <<< "$(sass_stat "$LOGDIR/sass/${PBIN}.txt" kernel_qmrv_gpu)"
  if [[ "$SASS_CHECK" != "1" ]]; then info "S10" "not checked"
  elif [[ "$O_SHA" == "$QMRV_SHA_P" && "$O_REAL" == "$QMRV_REAL_P" ]]; then pass "S10_p_build_is_456s_kernel (sha $O_SHA, real $O_REAL)"
  else fail "S10_p_build_differs_from_456" "sha $O_SHA real $O_REAL, recorded $QMRV_SHA_P / $QMRV_REAL_P"; summary_exit; fi
fi
if [[ -s rev386_validation_helpers.py ]]; then rm -f "$PY_BIN"; "$CODON" build -release "$PY_SRC" > "$LOGDIR/06_codon_${REV}.log" 2>&1
  [[ -x "$PY_BIN" ]] && pass "CB_codon_build[$PY_BIN]" || fail "CB_codon_build" "$(tail -2 "$LOGDIR/06_codon_${REV}.log")"
else info "CB_codon_build" "skipped (rev386_validation_helpers.py not here)"; fi
[[ "$HARDFAIL" -gt 0 ]] && summary_exit
if [[ "$GPU" != "1" ]]; then info "GPU" "GPU=0: stopping after the builds"; summary_exit; fi

printf 'cell\tN\tshape\tkernel_ms\ttotal_sum\tresults_sha\tper_record_sha\tsm_mhz\tpower_w\ttemp_c\tclk_samples\n' > "$TSV"
gpu_empty() { local apps; apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr -d ' ')"; [[ -z "$apps" ]] || { fail "$1_gpu_empty_before" "compute process(es) present: $apps"; return 1; }; }
LOGIC_RE='\[gpu-logic\].*logic=qmrv .*qmrv_poploop=2 .*qmrv_idem=1 qmrv_noundo=1 qmrv_twocf=1 .*qmrv_posb=1 qmrv_slk=0 qmrv_pb=1 qmrv_fsc='
declare -A KMS; declare -A PWR; declare -A SMC; declare -A RECSHA
run_cell() { # TAG N MB [BINARY FSC]
  local tag="$1" n="$2" mb="$3" bin="${4:-$CU_BIN}" fsc="${5:-3}" lg="$LOGDIR/cell_$1.log" out="$LOGDIR/bins/$1_results.bin" rec="$LOGDIR/bins/$1_rec.bin"
  gpu_empty "$tag" || return 1
  echo "time,sm_mhz,mem_mhz,power_w,temp_c,util_pct" > "$LOGDIR/clk_${tag}.tsv"
  ( while true; do nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader,nounits 2>/dev/null; sleep "$CLK_INTERVAL"; done ) >> "$LOGDIR/clk_${tag}.tsv" 2>/dev/null &
  local clkpid=$! rc
  env -u NQ_PAD_MB -u NQ_CARVEOUT -u NQ_EXTRA_CTX -u NQ_LAYOUT NQ_REC_OUT="$rec" NQ_BLOCK=64 NQ_MAX_BLOCKS="$mb" NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 \
    timeout --signal=TERM --kill-after=60s 30m "./$bin" "$n" "${INP[$n]}" "$out" "${ORACLE[$n]}" > "$lg" 2>&1; rc=$?
  kill "$clkpid" 2>/dev/null; wait "$clkpid" 2>/dev/null || true
  local kms tot sha="-" rsha="-" rsz=0 c_sm c_pw c_tc c_n c_hist; kms="$(field "$lg" kernel_ms)"; tot="$(field "$lg" total_sum)"
  [[ -s "$out" ]] && sha="$(sha256sum "$out" | cut -c1-8)"; rm -f "$out"
  [[ -s "$rec" ]] && { rsha="$(sha256sum "$rec" | cut -c1-16)"; rsz="$(stat -c %s "$rec")"; }; rm -f "$rec"
  read -r c_sm c_pw c_tc c_n c_hist <<< "$(clk_stat "$LOGDIR/clk_${tag}.tsv" "$(stat -c %Y "$lg")" "${kms:-0}")"
  printf '%s\t%s\t64x%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$tag" "$n" "$mb" "${kms:-?}" "${tot:-?}" "$sha" "$rsha" "$c_sm" "$c_pw" "$c_tc" "$c_n" >> "$TSV"
  if ! { [[ "$rc" == "0" && -n "$kms" && "$tot" == "${ORACLE[$n]}" ]] && grep -q '\[gpu-run-correctness\] MATCH' "$lg" && grep -q "\[gpu-config\] BLOCK=64 MAX_BLOCKS=${mb} " "$lg" && grep -q "${LOGIC_RE}${fsc}" "$lg" && grep -q 'local_bytes_per_thread=96 ' "$lg"; }; then
    fail "$tag" "rc=$rc total_sum=${tot:-?} (oracle ${ORACLE[$n]}), kernel_ms=${kms:-?}, or the log lacks MATCH / 64x${mb} / qmrv_pb=1 qmrv_fsc=$fsc / 96 B ($(tail -1 "$lg" | cut -c1-120))"; return 1; fi
  if [[ "$mb" == "$PROD_SHAPE" && "$sha" != "${BINSHA[$n]}" ]]; then fail "${tag}_results_sha" "$sha, production's at 64x${PROD_SHAPE} is ${BINSHA[$n]}"; return 1; fi
  if [[ "$rsha" == "-" || "$rsz" != "$(( $(stat -c %s "${INP[$n]}") / 28 * 8 ))" ]]; then fail "${tag}_per_record_file" "no per-record file, or $rsz bytes is not 8 x the records of the input"; return 1; fi
  if [[ -z "${RECSHA[$n]:-}" ]]; then RECSHA[$n]="$rsha"
  elif [[ "$rsha" != "${RECSHA[$n]}" ]]; then fail "${tag}_per_record_results_differ" "sha $rsha, the first N=$n cell's is ${RECSHA[$n]}"; return 1; fi
  KMS[$tag]="$kms"; PWR[$tag]="$c_pw"; SMC[$tag]="$c_sm"
  pass "$tag [N=$n, 64x${mb}, fsc=$fsc] kernel_ms=$kms total_sum=$tot MATCH; per-record sha ${rsha:0:8} ($(( rsz / 8 )) records)$([[ "$mb" == "$PROD_SHAPE" ]] && echo ", results sha $sha = production's") | SM $c_sm MHz ($c_hist), $c_pw W, $c_tc C"
}
banner "N=21: W0 (warm-up), then $REPS rounds of 64 x { $SHAPES }"
run_cell W0 21 "$BASE" || summary_exit
info "W0" "warm-up, not counted (${KMS[W0]} ms = $(ratio "${KMS[W0]}" "${PROD[21]}") x 457's ${PROD[21]})"
for r in $(seq 1 "$REPS"); do for mb in $SHAPES; do run_cell "S${mb}_${r}" 21 "$mb" || summary_exit; done; done
pass "per_record_results_are_the_same_at_every_shape (N=21: $(( 1 + REPS * $(echo $SHAPES | wc -w) )) cells, sha ${RECSHA[21]:0:8})"
if [[ "$R21P" == "1" ]]; then
  run_cell R21p 21 "$PROD_SHAPE" "$PBIN" 0 || summary_exit
  pass "R21p_b_equals_p_on_every_record_of_N21 (the -DQMRV_FSC=0 build's per-record file is the default's: sha ${RECSHA[21]:0:8})"
  info "R21p" "p ${KMS[R21p]} ms at 64x${PROD_SHAPE} (456's production value 27880.740)"
fi
mean_of() { local key="$1" which="$2" s=0 n=0 r v; for r in $(seq 1 "$REPS"); do if [[ "$which" == "k" ]]; then v="${KMS[S${key}_${r}]}"; else v="${PWR[S${key}_${r}]}"; fi; s="$(awk -v a="$s" -v b="$v" 'BEGIN{printf "%.3f", a+b}')"; n=$((n+1)); done; awk -v s="$s" -v n="$n" 'BEGIN{printf "%.3f", s/n}'; }
declare -A MEAN; declare -A MPW; declare -A REL
for mb in $SHAPES; do MEAN[$mb]="$(mean_of "$mb" k)"; MPW[$mb]="$(mean_of "$mb" p)"; done
BEST=""; for mb in $SHAPES; do REL[$mb]="$(ratio "${MEAN[$mb]}" "${MEAN[$BASE]}")"
  info "shape[64x${mb}]" "mean ${MEAN[$mb]} ms = ${REL[$mb]} x 64x${BASE} ; $(for r in $(seq 1 "$REPS"); do printf '%s ' "${KMS[S${mb}_${r}]}"; done)ms ; ${MPW[$mb]} W ; $(( mb / 80 )) blocks an SM"
  [[ "$mb" != "$BASE" ]] && { [[ -z "$BEST" ]] || le "${MEAN[$mb]}" "${MEAN[$BEST]}"; } && BEST="$mb"; done
info "base" "64x${BASE} mean ${MEAN[$BASE]} ms = $(ratio "${MEAN[$BASE]}" "${PROD[21]}") x 457's ${PROD[21]} ; the two rounds differ by $(awk -v a="${KMS[S${BASE}_1]}" -v b="${KMS[S${BASE}_${REPS}]}" 'BEGIN{d=(b-a)/a*100; printf "%+.2f %%", d}')"
if [[ -n "${MEAN[1280]:-}" && "$BASE" == "1120" ]]; then
  if band "${REL[1280]}" 0.960 1.010; then pass "P1_64x1280_in_band (${REL[1280]}, registered 0.960 .. 1.010)"; else info "P1_outside_statement" "64x1280 = ${REL[1280]} x 64x1120 (registered 0.960 .. 1.010)"; fi
  if [[ -n "${MEAN[1200]:-}" ]]; then lo="$(awk -v a="${REL[1280]}" 'BEGIN{m=(a<1)?a:1; printf "%.4f", m-0.005}')"; hi="$(awk -v a="${REL[1280]}" 'BEGIN{m=(a>1)?a:1; printf "%.4f", m+0.005}')"
    if band "${REL[1200]}" "$lo" "$hi"; then pass "P2_64x1200_between (${REL[1200]} in $lo .. $hi)"; else info "P2_outside_statement" "64x1200 = ${REL[1200]} x 64x1120, not in $lo .. $hi"; fi; fi
  dpw="$(awk -v a="${MPW[1280]}" -v b="${MPW[1120]}" 'BEGIN{printf "%+.1f", a-b}')"
  if le 1.0 "$dpw"; then pass "P3_64x1280_draws_more ($dpw W: ${MPW[1280]} against ${MPW[1120]})"; else info "P3_outside_statement" "64x1280 draws $dpw W against 64x1120 (${MPW[1280]} / ${MPW[1120]}; registered >= +1 W)"; fi
fi

banner "Verdict at N=21   (the line: <= $ADOPT x 64x${BASE})"
if [[ -z "$BEST" ]]; then info "ADOPTION_RULE_NOT_MET" "no other shape was run"; summary_exit; fi
if ! le "${REL[$BEST]}" "$ADOPT"; then
  info "ADOPT[N=21]" "the fastest other shape is 64x${BEST} = ${REL[$BEST]} x 64x${BASE} : NOT <= $ADOPT"
  info "ADOPTION_RULE_NOT_MET" "the shape stays 64x${BASE}; production stays 457. The axis is closed for this kernel."
  summary_exit
fi
info "ADOPT[N=21]" "64x${BEST} = ${REL[$BEST]} x 64x${BASE} <= $ADOPT"
INP[22]="$(locate "${IN[22]}")"
if [[ "$N22" == "0" || -z "${INP[22]}" ]]; then info "N22" "left out (N22=$N22, input $([[ -n "${INP[22]}" ]] && echo found || echo "not found")): the line is met at N=21 only"; summary_exit; fi
banner "N=22: 64 x $BEST   (the line: <= $ADOPT x 457's ${PROD[22]} ms)"
run_cell "T22_${BEST}" 22 "$BEST" || summary_exit
R22="$(ratio "${KMS[T22_${BEST}]}" "${PROD[22]}")"
if le "$R22" "$ADOPT"; then info "ADOPT[N=22]" "$R22 <= $ADOPT"; info "ADOPTION_RULE_MET" "64x${BEST}: N=21 ${REL[$BEST]} x, N=22 $R22 x -> 460 makes it the default and runs -g 21 23 (N=23 sits at the power cap: judged there)"
else info "ADOPT[N=22]" "$R22 : NOT <= $ADOPT"; info "ADOPTION_RULE_NOT_MET" "the shape stays 64x${BASE}; production stays 457"; fi
summary_exit
