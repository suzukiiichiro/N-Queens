#!/usr/bin/env bash
# 439_validate.sh -- MEASUREMENT: ncu on the production kernel (kernel_qmrv_gpu of 436), per .cu line. No code change.
#   Production stays 436; the kernel source is 438's = 436's.
#
# WHY: the new trip is to be designed against how the warp spends its instruction slots. My figure (a lane does useful work in
#   about 44 % of the slots its warp executes: padding rows 23 %, pops 14 %, the two-row count 6 %) is an ESTIMATE from piece
#   sizes written down at 427. ncu measures it: instructions executed and lanes active per .cu line (the production build line
#   has -lineinfo already), and whether the SM lacks issue slots or eligible warps.
#
#   S0 static: the .py's 439 note, tags, table entry, 3/3 vs 438Py (when found); .cu kernel region sha == 419's, code region
#      0/0 vs 438's .cu (when found), the qmrv defaults are 436's                                                           HARD
#   S1 ptxas / S2-S8 SASS of the 426 kernels / S9 kernel_qmrv_gpu == 436's (7acf5954, 697)                                  HARD
#   sudo -n true (ncu needs root on this machine: 317 / 352)                                                                HARD
#   A21   the production cell: 64 x 1120, all of N=21. Oracle, claims, results.bin sha == production's                      HARD
#   slice every EVERY-th record of the N=21 production input (default 8: 253,160 records)
#   D140  plain run of the slice at 64 x 140 (28 records a lane, as production at N=21);  D1120 the same at 64 x 1120.
#         The two totals are equal                                                                                          HARD
#   N1    ncu, the slice, 64 x 140, no helper: SourceCounters InstructionStats WarpStateStats (retried with SourceCounters
#         alone). total == D140's                                                                                           HARD
#         exports: details, source page (text and csv), raw page                                                            INFO
#   N2    ncu, all of N=21 (N2_FULL=0: the slice), 64 x 1120, helper as production (retried without it):
#         SchedulerStats WarpStateStats InstructionStats MemoryWorkloadAnalysis Occupancy LaunchStats. total == oracle      HARD
#   An ncu that fails or runs out of time is INFO (this revision measures; it does not stop). P1 / P2 are read from the
#   details text when the lines are there; P3 / P4 are judged on Claude's side from the per-line tables in the tarball.
#
# USAGE: bash 439_validate.sh 2>&1 | tee 439_validate_stdout.log   (inside screen). About 20 - 40 min (ncu's overhead is not known).
#   STATIC_ONLY=1; SKIP_BUILD=1; EVERY=16 (a smaller slice); N1=0 / N2=0 (leave a cell out); N2_FULL=0; NCU_TIMEOUT=60m;
#   NCU=/path/to/ncu; N1_SECTIONS / N2_SECTIONS (space separated section identifiers).

set -u
REV="439"
SKIP_BUILD="${SKIP_BUILD:-0}"; STATIC_ONLY="${STATIC_ONLY:-0}"
SEARCH_ROOT="${SEARCH_ROOT:-$HOME}"
PY_SRC="${PY_SRC:-439Py_kernel_maxd16_final.py}"; PY_BIN="${PY_BIN:-${PY_SRC%.py}}"
PREV_PY="${PREV_PY:-438Py_kernel_maxd16_final.py}"; PREV_CU="${PREV_CU:-438_kernel_maxd16.cu}"
CU_SRC="${CU_SRC:-439_kernel_maxd16.cu}"; CU_BIN="${CU_BIN:-439_kernel_maxd16}"
BK="${BK:-64}"; MB="${MB:-1120}"; MBS="${MBS:-140}"; EVERY="${EVERY:-8}"
N1="${N1:-1}"; N2="${N2:-1}"; N2_FULL="${N2_FULL:-1}"; NCU_TIMEOUT="${NCU_TIMEOUT:-45m}"
N1_SECTIONS="${N1_SECTIONS:-SourceCounters InstructionStats WarpStateStats}"
N2_SECTIONS="${N2_SECTIONS:-SchedulerStats WarpStateStats InstructionStats MemoryWorkloadAnalysis Occupancy LaunchStats}"
KERNEL_SHA_419="3b67e26c23bf3454"; QMRV_SHA_427="${QMRV_SHA_C8:-7acf595459d4b7a3}"; QMRV_REAL_427="${QMRV_REAL_C8:-697}"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"; CUOBJDUMP="${CUOBJDUMP:-/usr/local/cuda/bin/cuobjdump}"; CODON="${CODON:-codon}"; ARCH="${ARCH:-sm_86}"
NCU="${NCU:-$(command -v ncu 2>/dev/null || echo /usr/local/cuda/bin/ncu)}"
CLK_INTERVAL="${CLK_INTERVAL:-5}"; SASS_CHECK="${SASS_CHECK:-1}"
declare -A ORACLE=([21]="${ORACLE21:-314666222712}")
declare -A PROD=([21]=40238.012)                                           # 436 (qmrv p2, centre-first slots, 64 x 1120)
declare -A BINSHA=([21]="${BINSHA21:-aaee8e8926b718e2}")                   # stride 71,680 (431)
TS="$(date +%Y%m%d_%H%M%S)"; LOGDIR="${LOGDIR:-${REV}_validate_${TS}}"; TSV="$LOGDIR/${REV}_results.tsv"
PASS=0; FAIL=0; HARDFAIL=0; declare -a FAILED_CHECKS=()
pass() { PASS=$((PASS+1)); echo "OK    $1"; }
# a registered refutation (P*_REFUTED*) is listed as a FAIL but is not a HARD failure
fail() { FAIL=$((FAIL+1)); [[ "$1" == P*_REFUTED* ]] || HARDFAIL=$((HARDFAIL+1)); FAILED_CHECKS+=("$1"); echo "FAIL  $1: $2"; }
info() { echo "INFO  $1: $2"; }
banner() { echo; echo "======================================================"; echo "$*"; echo "======================================================"; }
ratio() { awk -v a="$1" -v b="$2" 'BEGIN{ if (b+0 == 0) print "nan"; else printf "%.4f", a/b }'; }
band() { awk -v x="$1" -v lo="$2" -v hi="$3" 'BEGIN{exit !(x>=lo && x<=hi)}'; }
hms() { awk -v k="${1:-0}" 'BEGIN{printf "%d:%02d:%04.1f", int(k/3600000), int(k/60000)%60, (k/1000)%60}'; }
summary_exit() {
  if [[ -d "$LOGDIR" ]]; then
    { echo "=== $REV env (post) $(date -Is) ==="; nvidia-smi 2>&1; } > "$LOGDIR/99_env_post.txt" 2>&1
    sudo -n chown -R "$(id -u):$(id -g)" "$LOGDIR" 2>/dev/null || true       # the ncu cells ran as root
    rm -f "$LOGDIR"/bins/*_results.bin "$LOGDIR"/bins/slice_*.bin 2>/dev/null
    for r in "$LOGDIR"/ncu/*.ncu-rep; do [[ -f "$r" && "$(stat -c %s "$r")" -gt 80000000 ]] && { echo "INFO  ncu_report_left_out_of_the_tarball: $r ($(stat -c %s "$r") bytes) -> kept as ./$(basename "$r")"; mv "$r" .; }; done
    TARBALL="${LOGDIR}.tar.gz"; tar czf "$TARBALL" "$LOGDIR" 2>/dev/null && echo "tarball: $TARBALL"
  fi
  echo; echo "===== ${REV} summary ====="; echo "OK=$PASS  FAIL=$FAIL  (HARD failures: $HARDFAIL)"
  if [[ "$FAIL" -gt 0 ]]; then echo "FAILED CHECKS (registered refutations are listed here too -- read the label):"; for c in "${FAILED_CHECKS[@]}"; do echo "  - $c"; done; exit 1; fi
  exit 0
}
# locate <glob>: here first (newest), then anywhere under SEARCH_ROOT; prints an absolute path or nothing
locate() {
  local f; f="$(ls -t $1 2>/dev/null | head -1)"
  if [[ -n "$f" && -s "$f" ]]; then echo "$PWD/$f"; return; fi
  f="$(find "$SEARCH_ROOT" \( -type f -o -type l \) -name "$1" 2>/dev/null | while read -r x; do [[ -s "$x" ]] && { echo "$x"; break; }; done)"
  [[ -n "$f" ]] && echo "$f"
}
nrec() { echo $(( $(stat -L -c %s "$1" 2>/dev/null || echo 0) / 28 )); }

# ---------------------------------------------------------------------
# 1. Static (S0)
# ---------------------------------------------------------------------
for f in "$PY_SRC" "$CU_SRC"; do [[ -f "$f" ]] && pass "file_present[$f]" || fail "file_present[$f]" "missing"; done
[[ "$FAIL" -gt 0 ]] && { echo "OK=$PASS FAIL=$FAIL"; exit 1; }
# the PRODUCTION input, by its preset count and its record count (438 r2)
EXPIN21="${EXPIN21:-2025282}"
INP21="$(locate "constellations_N21_6.bin.soa_ref_361.bin.*sched394f.bin")"
if [[ -n "$INP21" && -s "$INP21" && "$(nrec "$INP21")" != "$EXPIN21" ]]; then fail "input_records[N=21]" "$INP21 has $(nrec "$INP21") records, the production input has $EXPIN21"
elif [[ -n "$INP21" && -s "$INP21" ]]; then pass "input_located[N=21] $INP21 ($(nrec "$INP21") records, 6 preset queens: the production input)"
else fail "input_located[N=21]" "no constellations_N21_6.bin.*.sched394f.bin here or under $SEARCH_ROOT"; fi
py_code_region() { python3 -c "
import sys
lines=open(sys.argv[1],encoding='utf-8').read().split('\n')
i=next(i for i,l in enumerate(lines) if l.startswith('import '))
sys.stdout.write('\n'.join(l for l in lines[i:] if not l.lstrip().startswith('#')))
" "$1"; }
py_code_region "$PY_SRC" > "/tmp/${REV}_code_only.py"; CODE="/tmp/${REV}_code_only.py"
grep -q "^## ${REV} " "$PY_SRC" && pass "py_revision_note_present (the '## ${REV} ...' block in the docstring)" || fail "py_revision_note_present" "no '## ${REV} ...' note block in the .py"
grep -qE "^REV_TAG:str=\"${REV}\"" "$CODE" && pass "source_rev_tag_is_${REV}" || fail "source_rev_tag_is_${REV}" "wrong REV_TAG"
grep -qF "CRunnerEntry(17,\"./${CU_BIN}\",\"NQ_BLOCK=${BK} NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 \"" "$CODE" && pass "source_table_entry_maxd17_${REV}_binary_NQ_BLOCK_${BK}_NQ_LOGIC_qmrv_helper_prefix" || fail "source_table_entry" "table entry wrong"
grep -qE "^A10G_FINAL_DEFAULT_MAX_BLOCKS:int=${MB}\b" "$CODE" && grep -qE "^A10G_FINAL_DEFAULT_BLOCK:int=32\b" "$CODE" && pass "source_default_max_blocks_is_${MB} (the .py own BLOCK stays 32; the runner gets NQ_BLOCK=${BK} from the table)" || fail "source_default_max_blocks_is_${MB}" "default not ${MB}"
[[ -f "$PREV_PY" ]] || PREV_PY="$(find "$SEARCH_ROOT" -name 438Py_kernel_maxd16_final.py 2>/dev/null | head -1)"
if [[ -n "$PREV_PY" && -f "$PREV_PY" ]]; then
  py_code_region "$PREV_PY" > "/tmp/${REV}_prev_code.py"
  PR_=$(diff "/tmp/${REV}_prev_code.py" "$CODE" | grep -c '^<' || true); PA_=$(diff "/tmp/${REV}_prev_code.py" "$CODE" | grep -c '^>' || true)
  [[ "$PR_" == "3" && "$PA_" == "3" ]] && pass "py_diff_fingerprint_vs_438Py (removed=3 added=3 EXECUTABLE lines: the two tags and the binary name; $PREV_PY)" || fail "py_diff_fingerprint_vs_438Py" "removed=$PR_ added=$PA_, expected 3/3"
else info "py_diff_fingerprint_vs_438Py" "skipped (438Py not found)"; fi
cu_code_region() { python3 - "$1" <<'PYEOF'
import sys
def strip(src):
    out=[]; i=0; n=len(src); in_str=None
    while i<n:
        c=src[i]
        if in_str:
            out.append(c)
            if c=='\\' and i+1<n: out.append(src[i+1]); i+=2; continue
            if c==in_str: in_str=None
            i+=1; continue
        if c in ('"',"'"): in_str=c; out.append(c); i+=1; continue
        if src.startswith('/*',i):
            j=src.find('*/',i+2); j=n if j<0 else j+2
            out.append('\n'*src[i:j].count('\n')); i=j; continue
        if src.startswith('//',i):
            j=src.find('\n',i); j=n if j<0 else j
            i=j; continue
        out.append(c); i+=1
    return ''.join(out)
lines=strip(open(sys.argv[1],encoding='utf-8').read()).split('\n')
try: k=next(i for i,l in enumerate(lines) if l.startswith('#include'))
except StopIteration: k=0
sys.stdout.write('\n'.join(l.rstrip() for l in lines[k:] if l.strip())+'\n')
PYEOF
}
extract_kernel() { awk '/^static uint64_t process_one_task\(/{f=1} f{print} /^    results\[tid\] = thread_total;/{g=1} g&&/^}/{exit}' "$1"; }
cu_code_region "$CU_SRC" > "/tmp/${REV}_cur_code.cu"
KB="$(extract_kernel "/tmp/${REV}_cur_code.cu" | sha256sum | cut -d' ' -f1)"
[[ "$KB" == "$KERNEL_SHA_419"* ]] && pass "cu_kernel_region_sha_is_419s (${KB:0:16})" || fail "cu_kernel_region_sha" "sha ${KB:0:16} != $KERNEL_SHA_419"
[[ -f "$PREV_CU" ]] || PREV_CU="$(find "$SEARCH_ROOT" -name 438_kernel_maxd16.cu 2>/dev/null | head -1)"
if [[ -n "$PREV_CU" && -f "$PREV_CU" ]]; then
  cu_code_region "$PREV_CU" > "/tmp/${REV}_prev_code.cu"
  CR_=$(diff "/tmp/${REV}_prev_code.cu" "/tmp/${REV}_cur_code.cu" | grep -c '^<' || true); CA_=$(diff "/tmp/${REV}_prev_code.cu" "/tmp/${REV}_cur_code.cu" | grep -c '^>' || true)
  [[ "$CR_" == "0" && "$CA_" == "0" ]] && pass "cu_code_region_is_438s (removed=0 added=0 code lines, comments aside; $PREV_CU)" || fail "cu_code_region_is_438s" "removed=$CR_ added=$CA_, expected 0/0"
else info "cu_code_region_is_438s" "skipped (438 .cu not found)"; fi
grep -qE '^#define QMRV_FORCED 0\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_K 8\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_CKPT 0\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_POPLOOP 2\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_COVER 1\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_ORDER 1\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_ORDER_C 8\b' "/tmp/${REV}_cur_code.cu" && pass "cu_qmrv_defaults_are_436s (K 8, FORCED 0, CKPT 0, POPLOOP 2, COVER 1, ORDER 1, ORDER_C 8)" || fail "cu_qmrv_defaults" "the defaults are not 436's"
grep -q "rev${REV} " "$CU_SRC" && pass "cu_header_note_present" || fail "cu_header_note_present" "no rev${REV} note"
mkdir -p "$LOGDIR/sass" "$LOGDIR/bins" "$LOGDIR/ncu"; pass "logdir_created[$LOGDIR]"
{ echo "=== $REV env (pre) $(date -Is) ==="; nvidia-smi 2>&1; "$NCU" --version 2>&1 | head -3; } > "$LOGDIR/00_env_pre.txt" 2>&1
[[ "$HARDFAIL" -gt 0 ]] && summary_exit
[[ "$STATIC_ONLY" == "1" ]] && { info "STATIC_ONLY" "stopping before the build"; summary_exit; }

# ---------------------------------------------------------------------
# 2. Build, ptxas (S1), SASS (S2-S9)
# ---------------------------------------------------------------------
[[ ! -x "$NVCC" ]] && NVCC="nvcc"; [[ ! -x "$CUOBJDUMP" ]] && CUOBJDUMP="cuobjdump"
ptx_stats() { FR="$(grep -A3 "$1" "$2" | grep -o '[0-9]* bytes stack frame' | head -1 | cut -d' ' -f1)"; SP="$(grep -A3 "$1" "$2" | grep -o '[0-9]* bytes spill stores, [0-9]* bytes spill loads' | head -1)"; RG="$(grep -A3 "$1" "$2" | grep -o 'Used [0-9]* registers' | head -1 | grep -o '[0-9]*')"; }
# sass_stat <dump> <function substring> [load mnemonic prefix]: sha16 / real instructions / shortest backward loop holding that load / all lines
sass_stat() { python3 - "$1" "$2" "${3:-LDL}" <<'PYEOF'
import sys,re,hashlib
out={};cur=None
for line in open(sys.argv[1],errors='replace'):
    m=re.match(r'\s*Function\s*:\s*(\S+)',line)
    if m: cur=m.group(1); out[cur]=[]; continue
    if cur is None: continue
    m=re.match(r'\s*/\*([0-9a-fA-F]+)\*/\s*(.*?);\s*(/\*.*\*/)?\s*$',line)
    if m: out[cur].append((int(m.group(1),16),m.group(2).strip()))
k=[k for k in out if sys.argv[2] in k]
if len(k)!=1: print("CANNOT_LOCATE -1 -1 -1"); sys.exit(0)
I=out[k[0]]
real=sum(1 for _,s in I if not s.startswith('NOP'))
best=None
for a,s in I:
    m=re.match(r'(@!?P\d\s+)?BRA\s+(0x[0-9a-f]+)$',s)
    if not m: continue
    t=int(m.group(2),16)
    if t>=a: continue
    b=[x for x in I if t<=x[0]<=a]
    if any(x[1].startswith(sys.argv[3]) for x in b) and (best is None or len(b)<len(best)): best=b
print(hashlib.sha256('\n'.join(s for _,s in I).encode()).hexdigest()[:16], real, len(best) if best else -1, len(I))
PYEOF
}
# sass_fn <dump> <function substring> : that function's listing only
sass_fn() { python3 - "$1" "$2" <<'PYEOF'
import sys,re
cur=None; on=False
for line in open(sys.argv[1],errors='replace'):
    m=re.match(r'\s*Function\s*:\s*(\S+)',line)
    if m: on=(sys.argv[2] in m.group(1))
    if on: sys.stdout.write(line)
PYEOF
}
banner "Building"
if [[ "$SKIP_BUILD" == "1" ]]; then
  [[ -x "$CU_BIN" ]] && pass "existing_binary_used[$CU_BIN] (SKIP_BUILD=1)" || { fail "binaries_missing" "$CU_BIN absent and SKIP_BUILD=1"; summary_exit; }
else
  rm -f "$CU_BIN"; "$NVCC" -O3 -arch="$ARCH" -lineinfo -Xptxas -v -o "$CU_BIN" "$CU_SRC" -lcuda > "$LOGDIR/05_nvcc_${REV}.log" 2>&1
  [[ -x "$CU_BIN" ]] && pass "nvcc_build[$CU_BIN]" || { fail "nvcc_build" "$(grep -i error "$LOGDIR/05_nvcc_${REV}.log" | head -3)"; summary_exit; }
  L="$LOGDIR/05_nvcc_${REV}.log"
  for pair in 402:160 403:160 423:176 424:184 425:192; do IFS=: read -r LY want <<< "$pair"; ptx_stats "kernel_dfs_iter_gpu_maxd16ILi${LY}E" "$L"
    [[ "$FR" == "$want" && "$SP" == "0 bytes spill stores, 0 bytes spill loads" && "${RG:-99}" -le 44 ]] && pass "S1_ptxas_L${LY}_frame${want}_spill0_regs${RG}" || fail "S1_ptxas_L${LY}" "frame=${FR}B regs=${RG} ${SP} (expected $want / 0 / <= 44)"; done
  ptx_stats "kernel_queue_gpu" "$L"
  [[ "$FR" == "192" && "$SP" == "0 bytes spill stores, 0 bytes spill loads" ]] && pass "S1_ptxas_queue_frame192_spill0_regs${RG}" || fail "S1_ptxas_queue" "frame=${FR:-?}B regs=${RG:-?} ${SP:-no ptxas line}"
  ptx_stats "kernel_qmrv_gpu" "$L"
  [[ "$FR" == "112" && "$SP" == "0 bytes spill stores, 0 bytes spill loads" ]] && pass "S1_ptxas_qmrv_frame112_spill0_regs${RG} (436: 112 / 48)" || { fail "S1_ptxas_qmrv" "frame=${FR:-?}B regs=${RG:-?} ${SP:-no ptxas line}"; summary_exit; }
fi
"$CUOBJDUMP" -sass "./$CU_BIN" > "$LOGDIR/sass/${CU_BIN}.txt" 2>&1
if [[ "$SASS_CHECK" == "1" ]]; then
for trip in "kernel_dfs_iter_gpu_maxd16ILi402E:821302f227dcd160:446:S2_402" "kernel_dfs_iter_gpu_maxd16ILi403E:e940cb96e5e65fc4:445:S3_403" "kernel_dfs_iter_gpu_maxd16ILi423E:c8316e183df391d7:447:S4_423" "kernel_dfs_iter_gpu_maxd16ILi424E:f60ecee7eab9450b:447:S5_424" "kernel_dfs_iter_gpu_maxd16ILi425E:4e3b9e8f0366db1a:454:S6_425" "kernel_queue_gpu:66d7b91957692186:355:S8_queue"; do IFS=: read -r fn want wreal tag <<< "$trip"
  read -r N_SHA N_REAL N_LOOP N_TOT <<< "$(sass_stat "$LOGDIR/sass/${CU_BIN}.txt" "$fn" LDL.64)"
  [[ "$N_SHA" == "$want" && "$N_REAL" == "$wreal" ]] && pass "${tag}_sass_is_426s (sha $N_SHA, real $N_REAL)" || { fail "${tag}_sass_differs_from_426" "sha $N_SHA real $N_REAL, recorded $want / $wreal: stop"; summary_exit; }
done
read -r N_SHA N_REAL N_LOOP N_TOT <<< "$(sass_stat "$LOGDIR/sass/${CU_BIN}.txt" "kernel_qmrv_gpu" LDL)"
[[ "$N_SHA" == "$QMRV_SHA_427" && "$N_REAL" == "$QMRV_REAL_427" ]] && pass "S9_qmrv_sass_is_436s (sha $N_SHA, real $N_REAL: the production kernel)" || { fail "S9_qmrv_sass_differs_from_436" "sha $N_SHA real $N_REAL, recorded $QMRV_SHA_427 / $QMRV_REAL_427: stop"; summary_exit; }
for trip in "kernel_refill_gpu:1fa851e7544fbab9:S7_refill" "kernel_mrv_gpu:500eb8a37ec40f49:S7_mrv"; do IFS=: read -r fn want tag <<< "$trip"
  read -r N_SHA N_REAL N_LOOP N_TOT <<< "$(sass_stat "$LOGDIR/sass/${CU_BIN}.txt" "$fn" LDL)"; [[ "$N_SHA" == "$want" ]] && pass "${tag}_sass_is_426s (sha $N_SHA)" || info "${tag}_sass" "sha $N_SHA, recorded $want (not on the -g path)"; done
fi
if [[ "$SKIP_BUILD" != "1" && -s rev386_validation_helpers.py ]]; then rm -f "$PY_BIN"; "$CODON" build -release "$PY_SRC" > "$LOGDIR/06_codon_${REV}.log" 2>&1
  [[ -x "$PY_BIN" ]] && pass "CB_codon_build[$PY_BIN]" || { fail "CB_codon_build" "$(tail -3 "$LOGDIR/06_codon_${REV}.log")"; summary_exit; }
else info "CB_codon_build" "skipped (rev386_validation_helpers.py is not in this directory, or SKIP_BUILD=1); the .py differs from 438Py in two tags and the binary name"; fi
power_of() { python3 - "$1" <<'PYEOF'
import sys
p=[]
for l in open(sys.argv[1]).read().split('\n')[1:]:
    c=l.split(',')
    try:
        if len(c)>=6 and float(c[5])>50: p.append((float(c[3]),float(c[1])))
    except ValueError: pass
if len(p)<4: print("0 0 0 0")
else:
    lo=sum(1 for w,_ in p if w<200); print("%.0f %d %.0f %d"%(sum(w for w,_ in p)/len(p), lo*5, sum(c for _,c in p)/len(p), len(p)*5))
PYEOF
}

[[ "$HARDFAIL" -gt 0 ]] && summary_exit
# ---------------------------------------------------------------------
# 3. sudo, ncu
# ---------------------------------------------------------------------
if sudo -n true 2>/dev/null; then pass "sudo_n_true (ncu runs as root here)"; else fail "sudo_n_true" "sudo -n does not work: run 'sudo true' once in this shell, then start again"; summary_exit; fi
if [[ -x "$NCU" ]] || command -v "$NCU" >/dev/null 2>&1; then pass "ncu_found[$NCU] $("$NCU" --version 2>&1 | grep -io 'version [0-9.]*' | head -1)"; else fail "ncu_found" "no ncu at '$NCU' (set NCU=/path/to/ncu)"; summary_exit; fi
NCU="$(command -v "$NCU" 2>/dev/null || echo "$NCU")"

# ---------------------------------------------------------------------
# 4. Plain cells (direct runs, NQ_LOGIC=qmrv)
# ---------------------------------------------------------------------
printf 'cell\tN\tlogic\tshape\trecords\tkernel_ms\ttotal_sum\tresults_sha\twall_s\tstart\n' > "$TSV"
gpu_empty() { local apps; apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr -d ' ')"; [[ -z "$apps" ]] || { fail "$1_gpu_empty_before" "compute process(es) present: $apps"; return 1; }; }
field() { grep -o "$2=[0-9.]*" "$1" 2>/dev/null | head -1 | cut -d= -f2; }
run_cell() { # TAG N INPUT EXPECT('' = none) BLOCK MB TIMEOUT
  local tag="$1" n="$2" in="$3" exp="$4" bk="$5" mb="$6" to="$7" lg="$LOGDIR/cell_$1.log" out="$LOGDIR/bins/$1_results.bin"
  C_MS=""; C_TOT=""; gpu_empty "$tag" || return 1
  echo "time,sm_mhz,mem_mhz,power_w,temp_c,util_pct" > "$LOGDIR/clk_${tag}.tsv"
  ( while true; do nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader,nounits 2>/dev/null; sleep "$CLK_INTERVAL"; done ) >> "$LOGDIR/clk_${tag}.tsv" 2>/dev/null &
  local clkpid=$! start t0; start="$(date -Is)"; t0=$(date +%s)
  env -u NQ_PAD_MB -u NQ_CARVEOUT -u NQ_EXTRA_CTX -u NQ_LAYOUT -u NQ_REC_OUT NQ_BLOCK="$bk" NQ_MAX_BLOCKS="$mb" NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 \
    timeout --signal=TERM --kill-after=60s "$to" "./$CU_BIN" "$n" "$in" "$out" $exp > "$lg" 2>&1; local rc=$?
  kill "$clkpid" 2>/dev/null; wait "$clkpid" 2>/dev/null || true
  local kms tot recs pw lo mhz secs wall=$(( $(date +%s) - t0 ))
  kms="$(field "$lg" kernel_ms)"; tot="$(field "$lg" total_sum)"; recs="$(field "$lg" records)"
  read -r pw lo mhz secs <<< "$(power_of "$LOGDIR/clk_${tag}.tsv")"
  C_SHA="$(sha256sum "$out" 2>/dev/null | cut -c1-16)"
  printf '%s\t%s\tqmrv\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$tag" "$n" "${bk}x${mb}" "${recs:-?}" "${kms:-?}" "${tot:-?}" "$C_SHA" "$wall" "$start" >> "$TSV"
  rm -f "$out"
  if [[ "$rc" == "0" && -n "$kms" && -n "$tot" ]] && grep -q "\[gpu-config\] BLOCK=${bk} MAX_BLOCKS=${mb} " "$lg" && grep -q "claims=$(( ${recs:-0} + bk * mb )) " "$lg" && { [[ -z "$exp" ]] || { [[ "$tot" == "$exp" ]] && grep -q '\[gpu-run-correctness\] MATCH' "$lg"; }; }; then
    pass "${tag} [N=$n, ${bk}x${mb}, ${recs} records] kernel_ms=$kms ($(hms "$kms")) total_sum=$tot$([[ -n "$exp" ]] && echo " MATCH") | ${pw} W mean, SM ${mhz} MHz"; C_MS="$kms"; C_TOT="$tot"
  else fail "${tag}" "rc=$rc total_sum=${tot:-?} expected ${exp:-any} ($(tail -1 "$lg" | cut -c1-160))"; return 1; fi
}
banner "GPU: A21 (production, ${BK}x${MB}, all of N=21)"
run_cell A21 21 "$INP21" "${ORACLE[21]}" "$BK" "$MB" 20m || summary_exit
[[ "$C_SHA" == "${BINSHA[21]}" ]] && pass "A21_results_sha_is_productions (${C_SHA:0:8})" || { fail "A21_results_sha" "$C_SHA, production's is ${BINSHA[21]}"; summary_exit; }
A_MS="$C_MS"; RA="$(ratio "$C_MS" "${PROD[21]}")"
if band "$RA" 0.97 1.03; then pass "A21_within_3pct_of_436 ($RA x ${PROD[21]} ms)"; else info "A21_not_within_3pct_of_436" "$RA: the machine is not in its usual state (the profile is still valid as a profile)"; fi

banner "The slice: every ${EVERY}-th record of the N=21 input"
SL="$LOGDIR/bins/slice_N21_every${EVERY}.bin"
python3 - "$INP21" "$SL" "$EVERY" <<'PYEOF'
import sys
src, dst, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
d = open(src, 'rb').read(); n = len(d) // 28
with open(dst, 'wb') as f:
    for i in range(0, n, k): f.write(d[28 * i: 28 * i + 28])
PYEOF
SLN="$(nrec "$SL")"; [[ "$SLN" == "$(( (EXPIN21 + EVERY - 1) / EVERY ))" ]] && pass "slice_built[$SLN records = every ${EVERY}-th of $EXPIN21; $(( SLN / (BK * MBS) )) a lane at ${BK}x${MBS}]" || { fail "slice_built" "$SLN records"; summary_exit; }
run_cell D140 21 "$SL" "" "$BK" "$MBS" 20m || summary_exit
D_TOT="$C_TOT"; D_MS="$C_MS"
run_cell D1120 21 "$SL" "" "$BK" "$MB" 20m || summary_exit
[[ "$C_TOT" == "$D_TOT" ]] && pass "slice_total_is_the_same_at_both_shapes ($D_TOT)" || { fail "slice_total_differs" "${BK}x${MBS}: $D_TOT, ${BK}x${MB}: $C_TOT"; summary_exit; }
info "slice_time" "${BK}x${MBS}: $D_MS ms; ${BK}x${MB}: $C_MS ms (all of N=21 at ${BK}x${MB}: $A_MS ms). ncu repeats the run several times and N1 counts every instruction: if N1 runs into NCU_TIMEOUT=$NCU_TIMEOUT, start again with EVERY=32 SKIP_BUILD=1"

# ---------------------------------------------------------------------
# 5. ncu cells
# ---------------------------------------------------------------------
# ncu_cell TAG INPUT EXPECT_TOTAL MB HELPER "SECTIONS"  -> NC_OK=1 when the report exists and the run's total is right
ncu_cell() {
  local tag="$1" in="$2" exp="$3" mb="$4" helper="$5" secs="$6" lg="$LOGDIR/ncu/${1}_run.log" rep="$LOGDIR/ncu/${REV}_$1" out="$LOGDIR/bins/$1_results.bin" s args=()
  NC_OK=0; gpu_empty "$tag" || return 1
  for s in $secs; do args+=(--section "$s"); done
  local t0; t0=$(date +%s)
  sudo -n env NQ_BLOCK="$BK" NQ_MAX_BLOCKS="$mb" NQ_LOGIC=qmrv NQ_HELPER_CTX="$helper" NQ_HELPER_MB=128 \
    timeout --signal=TERM --kill-after=60s "$NCU_TIMEOUT" "$NCU" --launch-count 1 "${args[@]}" -f -o "$rep" "./$CU_BIN" 21 "$in" "$out" > "$lg" 2>&1; local rc=$?
  local wall=$(( $(date +%s) - t0 )) tot; tot="$(field "$lg" total_sum)"
  sudo -n rm -f "$out" 2>/dev/null
  printf '%s\t21\tqmrv+ncu\t%s\t%s\t%s\t%s\t-\t%s\t%s\n' "$tag" "${BK}x${mb}" "$(field "$lg" records)" "$(field "$lg" kernel_ms)" "${tot:-?}" "$wall" "helper=$helper sections=$secs" >> "$TSV"
  if [[ "$rc" != "0" || ! -s "$rep.ncu-rep" ]]; then info "${tag}_ncu_did_not_finish" "rc=$rc after ${wall} s, helper=$helper ($(grep -m1 -i 'error' "$lg" | cut -c1-200)$([[ "$rc" == "124" ]] && echo " TIMEOUT $NCU_TIMEOUT"))"; return 1; fi
  if [[ "$tot" != "$exp" ]]; then fail "${tag}_total_under_ncu" "total_sum=${tot:-?}, expected $exp: the profiled run is not the run"; return 1; fi
  pass "${tag} [ncu, ${BK}x${mb}, helper=$helper, ${wall} s] total_sum=$tot == the plain run's; report $rep.ncu-rep ($(stat -c %s "$rep.ncu-rep") bytes)"
  sudo -n chown "$(id -u):$(id -g)" "$rep.ncu-rep" "$lg" 2>/dev/null || true
  "$NCU" --import "$rep.ncu-rep" --print-details all > "$LOGDIR/ncu/${tag}_details.txt" 2>&1
  "$NCU" --import "$rep.ncu-rep" --page raw --csv > "$LOGDIR/ncu/${tag}_raw.csv" 2>&1
  NC_OK=1
}
# metric_of FILE "label": the first number on the first line that has the label
metric_of() { grep -m1 -F "$2" "$1" 2>/dev/null | sed 's/,//g' | grep -o '[0-9][0-9.]*' | tail -1; }

if [[ "$N1" == "1" ]]; then
  banner "N1: ncu on the slice at ${BK}x${MBS} (lanes active per instruction, per .cu line). Sections: $N1_SECTIONS"
  ncu_cell N1 "$SL" "$D_TOT" "$MBS" 0 "$N1_SECTIONS"
  if [[ "$NC_OK" != "1" && "$HARDFAIL" -eq 0 && "$N1_SECTIONS" != "SourceCounters" ]]; then info "N1_retry" "once more with --section SourceCounters alone (the invocation of 318)"; ncu_cell N1 "$SL" "$D_TOT" "$MBS" 0 "SourceCounters"; fi
  if [[ "$NC_OK" == "1" ]]; then
    "$NCU" --import "$LOGDIR/ncu/${REV}_N1.ncu-rep" --page source > "$LOGDIR/ncu/N1_source.txt" 2>&1
    "$NCU" --import "$LOGDIR/ncu/${REV}_N1.ncu-rep" --page source --csv > "$LOGDIR/ncu/N1_source.csv" 2>&1
    "$NCU" --import "$LOGDIR/ncu/${REV}_N1.ncu-rep" --page source --print-source cuda,sass --csv > "$LOGDIR/ncu/N1_source_cuda_sass.csv" 2>&1
    info "N1_exports" "details $(wc -l < "$LOGDIR/ncu/N1_details.txt") lines, source page $(wc -l < "$LOGDIR/ncu/N1_source.txt") lines / csv $(wc -l < "$LOGDIR/ncu/N1_source.csv") lines, raw $(wc -l < "$LOGDIR/ncu/N1_raw.csv") lines"
    grep -iE 'Threads Executed|Threads Per Warp|Executed Instructions|Divergent|Branch' "$LOGDIR/ncu/N1_details.txt" | sed 's/^ */      /' | head -14
    AT=""; for lab in 'Avg. Not Predicated Off Threads Per Warp' 'Avg. Predicated-On Threads Executed' 'Avg. Active Threads Per Warp' 'Avg. Threads Executed'; do [[ -z "$AT" ]] && { AT="$(metric_of "$LOGDIR/ncu/N1_details.txt" "$lab")"; ATL="$lab"; }; done
    if [[ -z "$AT" ]]; then info "P1_not_read" "no 'Threads ...' line in the details (the raw csv has smsp__thread_inst_executed / smsp__inst_executed)"
    elif band "$AT" 21 27; then pass "P1_lanes_active_per_instruction_in_21_27 ($AT of 32; $ATL)"
    elif band "$AT" 28.5 32; then fail "P1_REFUTED_lanes_active_per_instruction" "$AT of 32 >= 28.5 ($ATL; stated 21 .. 27): the branches of T waste less than estimated"
    else info "P1_outside_statement" "$AT of 32 ($ATL), stated 21 .. 27"; fi
  fi
else info "N1" "left out (N1=0)"; fi

if [[ "$N2" == "1" ]]; then
  if [[ "$N2_FULL" == "1" ]]; then N2IN="$INP21"; N2EXP="${ORACLE[21]}"; N2WHAT="all of N=21"; else N2IN="$SL"; N2EXP="$D_TOT"; N2WHAT="the slice"; fi
  banner "N2: ncu on $N2WHAT at ${BK}x${MB} (issue slots, warp states, memory). Sections: $N2_SECTIONS"
  ncu_cell N2 "$N2IN" "$N2EXP" "$MB" 1 "$N2_SECTIONS"
  if [[ "$NC_OK" != "1" && "$HARDFAIL" -eq 0 ]]; then info "N2_retry" "once more without the helper context"; ncu_cell N2 "$N2IN" "$N2EXP" "$MB" 0 "$N2_SECTIONS"; fi
  if [[ "$NC_OK" != "1" && "$HARDFAIL" -eq 0 ]]; then info "N2_retry" "once more, SchedulerStats and WarpStateStats only, no helper"; ncu_cell N2 "$N2IN" "$N2EXP" "$MB" 0 "SchedulerStats WarpStateStats"; fi
  if [[ "$NC_OK" == "1" ]]; then
    grep -iE 'Eligible|Issued Warp|Active Warps|Warp Cycles Per|Threads Executed|Threads Per Warp|Hit Rate|Local Load|Local Store|Occupancy|Registers Per Thread|Issue Slot|Executed Ipc' "$LOGDIR/ncu/N2_details.txt" | sed 's/^ */      /' | head -30
    NE="$(metric_of "$LOGDIR/ncu/N2_details.txt" 'No Eligible')"
    if [[ -z "$NE" ]]; then info "P2_not_read" "no 'No Eligible' line in the details"
    elif band "$NE" 0 40; then pass "P2_no_eligible_warp_in_40pct_of_cycles_or_less ($NE %)"
    elif band "$NE" 50 100; then fail "P2_REFUTED_no_eligible_warp" "$NE % >= 50 (stated <= 40): the SM waits for warps, not for issue slots"
    else info "P2_outside_statement" "No Eligible $NE %, stated <= 40"; fi
  fi
else info "N2" "left out (N2=0)"; fi
info "P3_P4" "judged on Claude's side from ncu/N1_source*.csv (the row part's share of the instructions executed; the pop lines' share and lanes)"
banner "Results"; python3 - "$TSV" <<'PYEOF' | tee "$LOGDIR/9_cells.txt"
import sys
rows=[l.rstrip('\n').split('\t') for l in open(sys.argv[1])]
w=[max(len(r[i]) for r in rows if i<len(r)) for i in range(len(rows[0]))]
for r in rows: print('  '.join(c.ljust(w[i]) for i,c in enumerate(r)))
PYEOF
echo "results: $TSV"
summary_exit
