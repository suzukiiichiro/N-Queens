#!/usr/bin/env bash
# 427_validate.sh -- TRIAL: the mrv search made flat and put on the shared queue (NQ_LOGIC=qmrv, kernel_qmrv_gpu).
# The -g path stays 426's (queue). Nothing here changes production; the run decides whether 428 does.
#
# WHERE 426 ENDED (2026-11-20, OK=57 FAIL=0): -g runs the queue search. N=21 86,902.344 ms, N=22 760,723.5 ms,
#   N=23 6,993,309 ms (0.887 / 0.896 / 0.906 x the as-built values), 292 W, no tail.
#
#   S0 static: .py notes, tags, table entry (427 binary, NQ_LOGIC=queue), 3/3 vs 426Py (when found); .cu kernel region sha == 419's;
#      code region vs 426's .cu removed / added as recorded (when found); gcc CPU build; every input located BEFORE any GPU work  HARD
#   S1 ptxas: five instantiations as 419, queue 192 B / spill 0; qmrv recorded                                              HARD
#   S2-S8 SASS of every 426 kernel == the values recorded from the 426 binary (five, queue; refill, mrv info)               HARD
#   S9 qmrv SASS per variant: sha, instruction count, frame, registers (recorded; the listing goes into the tarball)
#   RS rowscan (CPU, NQ_LOGIC=rowscan): N=21, N=22 and N=25 inputs: every record 2..18 rows, static cover <= rows           HARD
#   Y2 CPU: qmrv == queue per record on the first CPU_CHECK_RECORDS (256) of slice C and of slice T                         HARD
#   Y2v CPU: every variant == queue on the first 64 records of slice C (a variant that fails is not run on the GPU)          HARD
#   Q21 queue, N=21, direct, MAX_BLOCKS 960: oracle, results.bin sha 1bfab090 -- the anchor of this session                  HARD
#   V_* each variant, N=21: oracle, per-record file == Q21's, results.bin sha 1bfab090                                       HARD
#       k8 (default: 8 rows a trip, forced rows, 16-bit frames, pop loop) / k6 / k4 / k8p0 (one frame a trip) /
#       k8f0 (no forced rows) / k8ck (24-byte checkpoints) / k4ck ; then the fastest frame variant at MAX_BLOCKS 1280
#   B5 slice B5 = every fifth record of slice B (61,440 records, N=25): queue, then the two fastest variants (plus the
#      fastest of the other stack kind): per-record file == queue's                                                         HARD
#   DM the fastest of those on slice B (307,200): total 6,910,807,391,840; results.bin sha c881e856 (MAX_BLOCKS 960);
#      every fifth per-record value == B5's                                                                                  HARD
#   QT / MT slice T (1,024 records, the depth-16 mark class), queue and that variant: per record equal; queue == CPU       HARD
#   M22 that variant at N=22: oracle (sha 9a6ca49e at 960). Q22 (queue, 13 min) is run when M22 is within 3 % of 760,723.5  HARD
#   G21 ./427Py_kernel_maxd16_final -g 21 21 (the production path with the 427 binary; only when the inputs are HERE)       HARD
#
#   PRE-REGISTERED (fixed 2026-11-26, before any GPU run; the model behind them is in the .cu header note):
#     P1 best variant / Q21 at N=21 in 0.60 .. 0.95.            Refuted: >= 1.00.
#     P2 best / queue on slice B5 (N=25) in 0.50 .. 0.85.       Refuted: >= 1.00.
#     P3 DM / 425's DQ960 (2,218,714.5 ms) within 0.05 of the B5 ratio.
#     P4 the best variant's mean board power at N=21 >= 240 W (423's mrv: 152 W; queue: 292 W). Refuted: < 200 W.
#     P5 k8 <= k6 <= k4 in time (trips 634 M / 750 M / 981 M on the N=21 sample); k8f0 slower than k8 by 3 .. 12 %.
#     P6 the frame variant at MAX_BLOCKS 1280 (16 warps / SM, 57 KB) <= 0.97 x its 960 cell. Refuted: >= 1.00.
#     No direction is stated for k8p0 against k8 or for the checkpoint variants: both trade trips against a longer T
#     or a larger frame, and only the cells can price that.
#   ADOPTION: every HARD, DM / DQ960 <= 0.95, the best variant <= 1.00 x Q21 at N=21 and M22 <= 1.00 x the N=22 anchor
#     -> 428 puts NQ_LOGIC=qmrv (the winning flags as defaults) on the -g path, N=21..25, oracle-gated at each N.
#     If N=25 holds and N=21 or N=22 does not: reported NOT adopted; Suzuki decides (qmrv from N=24 / 25 up only is possible).
#     Otherwise recorded and closed; 426 stays.
#
# USAGE (NQ_CRunner; any directory -- inputs are searched under $HOME; only G21 needs them here):
#   STATIC_ONLY=1 bash 427_validate.sh
#   screen -S nq427; bash 427_validate.sh 2>&1 | tee 427_validate_stdout.log     (detach: Ctrl+A then D -- NOT Ctrl+Z)
#   about 2 h. STOP_AFTER=screen stops after the N=21 cells (about 45 min); STOP_AFTER=b5 after slice B5 (about 1 h 15).
#   VARIANT_LIST="k8 k8ck" restricts the variants; SKIP_BUILD=1 reuses binaries; RUN_G=0 skips G21; RUN_Q22=1 forces Q22.

set -u
REV="427"
SKIP_BUILD="${SKIP_BUILD:-0}"; STATIC_ONLY="${STATIC_ONLY:-0}"; STOP_AFTER="${STOP_AFTER:-}"; RUN_G="${RUN_G:-1}"; RUN_Q22="${RUN_Q22:-0}"
SEARCH_ROOT="${SEARCH_ROOT:-$HOME}"
PY_SRC="${PY_SRC:-427Py_kernel_maxd16_final.py}"; PY_BIN="${PY_BIN:-${PY_SRC%.py}}"
PREV_PY="${PREV_PY:-426Py_kernel_maxd16_final.py}"; PREV_CU="${PREV_CU:-426_kernel_maxd16.cu}"
CU_SRC="${CU_SRC:-427_kernel_maxd16.cu}"; CU_BIN="${CU_BIN:-427_kernel_maxd16}"; CPU_BIN="${CPU_BIN:-427_cpu}"
CRLOG="${CRLOG:-427_crunner_logs}"
KERNEL_SHA_419="3b67e26c23bf3454"
CU_DIFF_REMOVED="${CU_DIFF_REMOVED:-12}"; CU_DIFF_ADDED="${CU_DIFF_ADDED:-536}"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"; CUOBJDUMP="${CUOBJDUMP:-/usr/local/cuda/bin/cuobjdump}"; CODON="${CODON:-codon}"; ARCH="${ARCH:-sm_86}"; GCC="${GCC:-gcc}"
CLK_INTERVAL="${CLK_INTERVAL:-5}"; SASS_CHECK="${SASS_CHECK:-1}"
CPU_CHECK_RECORDS="${CPU_CHECK_RECORDS:-256}"; CPU_VARIANT_RECORDS="${CPU_VARIANT_RECORDS:-64}"
NSL="${NSL:-25}"                                   # the N of the slices
ORACLE21="${ORACLE21:-314666222712}"; ORACLE22="${ORACLE22:-2691008701644}"; B_TOTAL="${B_TOTAL:-6910807391840}"
BINSHA21="${BINSHA21:-1bfab0900918dd44}"; BINSHA22="${BINSHA22:-9a6ca49e165bde40}"; BSHA="${BSHA:-c881e856}"; TSHA_425="${TSHA_425:-fe262a34}"
G22_MS="${G22_MS:-760723.5}"; DQ960_MS="${DQ960_MS:-2218714.5}"
TO21="${TO21:-20m}"; TOT_="${TOT_:-40m}"; TOB5="${TOB5:-45m}"; TOB="${TOB:-150m}"; TO22="${TO22:-50m}"
# variants: name:nvcc/gcc flags (k8 = the defaults = the main binary)
ALL_VARIANTS=("k8:" "k6:-DQMRV_K=6" "k4:-DQMRV_K=4" "k8p0:-DQMRV_POPLOOP=0" "k8f0:-DQMRV_FORCED=0" "k8ck:-DQMRV_CKPT=1" "k4ck:-DQMRV_K=4 -DQMRV_CKPT=1")
VARIANT_LIST="${VARIANT_LIST:-k8 k6 k4 k8p0 k8f0 k8ck k4ck}"
TS="$(date +%Y%m%d_%H%M%S)"; LOGDIR="${LOGDIR:-${REV}_validate_${TS}}"; TSV="$LOGDIR/${REV}_results.tsv"

PASS=0; FAIL=0; HARDFAIL=0; declare -a FAILED_CHECKS=()
pass() { PASS=$((PASS+1)); echo "OK    $1"; }
# a registered refutation (P?_REFUTED_*) is listed as a FAIL but is not a HARD failure
fail() { FAIL=$((FAIL+1)); [[ "$1" == P?_REFUTED* ]] || HARDFAIL=$((HARDFAIL+1)); FAILED_CHECKS+=("$1"); echo "FAIL  $1: $2"; }
info() { echo "INFO  $1: $2"; }
banner() { echo; echo "======================================================"; echo "$*"; echo "======================================================"; }
ratio() { awk -v a="$1" -v b="$2" 'BEGIN{ if (b+0 == 0) print "nan"; else printf "%.4f", a/b }'; }
band() { awk -v x="$1" -v lo="$2" -v hi="$3" 'BEGIN{exit !(x>=lo && x<=hi)}'; }
hms() { awk -v k="${1:-0}" 'BEGIN{printf "%d:%02d:%04.1f", int(k/3600000), int(k/60000)%60, (k/1000)%60}'; }
summary_exit() {
  if [[ -d "$LOGDIR" ]]; then
    { echo "=== $REV env (post) $(date -Is) ==="; nvidia-smi 2>&1; } > "$LOGDIR/99_env_post.txt" 2>&1
    rm -f "$LOGDIR"/bins/*_rec.bin "$LOGDIR"/bins/*_sliceB5.bin 2>/dev/null     # large (N=22 per record: 230 MB); the shas are in the tsv
    find "$LOGDIR/bins" -name '*_results.bin' ! -name 'Q21_*' ! -name 'DM_*' ! -name 'M22_*' ! -name 'QB5_*' -delete 2>/dev/null
    TARBALL="${LOGDIR}.tar.gz"; tar czf "$TARBALL" "$LOGDIR" 2>/dev/null && echo "tarball: $TARBALL"
  fi
  echo; echo "===== ${REV} summary ====="; echo "OK=$PASS  FAIL=$FAIL  (HARD failures: $HARDFAIL)"
  if [[ "$FAIL" -gt 0 ]]; then echo "FAILED CHECKS (registered refutations are listed here too -- read the label):"; for c in "${FAILED_CHECKS[@]}"; do echo "  - $c"; done; exit 1; fi
  exit 0
}
vflags() { local v; for v in "${ALL_VARIANTS[@]}"; do [[ "${v%%:*}" == "$1" ]] && { echo "${v#*:}"; return; }; done; }
vbin() { [[ "$1" == "k8" ]] && echo "$CU_BIN" || echo "${REV}_qmrv_$1"; }
vcpu() { [[ "$1" == "k8" ]] && echo "$CPU_BIN" || echo "${REV}_cpu_$1"; }
vkind() { [[ "$(vflags "$1")" == *"QMRV_CKPT=1"* ]] && echo ck || echo fr; }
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
py_code_region() { python3 -c "
import sys
lines=open(sys.argv[1],encoding='utf-8').read().split('\n')
i=next(i for i,l in enumerate(lines) if l.startswith('import '))
sys.stdout.write('\n'.join(l for l in lines[i:] if not l.lstrip().startswith('#')))
" "$1"; }
py_code_region "$PY_SRC" > "/tmp/${REV}_code_only.py"; CODE="/tmp/${REV}_code_only.py"
NOTE_LINES=$(awk '/^# =+$/{f=1} f&&/^#/{n++} END{print n+0}' "$PY_SRC")
{ grep -q "^# ${REV} " "$PY_SRC" && [[ "$NOTE_LINES" -ge 20 ]]; } && pass "py_revision_notes_present ($NOTE_LINES comment lines)" || fail "py_revision_notes_present" "no '# ${REV} ...' note block (rule 8)"
grep -qE "^REV_TAG:str=\"${REV}\"" "$CODE" && pass "source_rev_tag_is_${REV}" || fail "source_rev_tag_is_${REV}" "wrong REV_TAG"
grep -qF "CRunnerEntry(17,\"./${CU_BIN}\",\"NQ_LOGIC=queue NQ_HELPER_CTX=1 NQ_HELPER_MB=128 \"" "$CODE" && pass "source_table_entry_maxd17_${REV}_binary_NQ_LOGIC_queue (the -g path stays the queue search)" || fail "source_table_entry" "table entry wrong"
grep -qE "^A10G_FINAL_DEFAULT_MAX_BLOCKS:int=960\b" "$CODE" && pass "source_default_max_blocks_is_960" || fail "source_default_max_blocks_is_960" "default not 960"
[[ -f "$PREV_PY" ]] || PREV_PY="$(find "$SEARCH_ROOT" -name 426Py_kernel_maxd16_final.py 2>/dev/null | head -1)"
if [[ -n "$PREV_PY" && -f "$PREV_PY" ]]; then
  py_code_region "$PREV_PY" > "/tmp/${REV}_prev_code.py"
  PR_=$(diff "/tmp/${REV}_prev_code.py" "$CODE" | grep -c '^<' || true); PA_=$(diff "/tmp/${REV}_prev_code.py" "$CODE" | grep -c '^>' || true)
  [[ "$PR_" == "3" && "$PA_" == "3" ]] && pass "py_diff_fingerprint_vs_426Py (removed=3 added=3 EXECUTABLE lines; $PREV_PY)" || fail "py_diff_fingerprint_vs_426Py" "removed=$PR_ added=$PA_, expected 3/3"
else info "py_diff_fingerprint_vs_426Py" "skipped (426Py not found)"; fi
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
[[ "$KB" == "$KERNEL_SHA_419"* ]] && pass "cu_kernel_region_sha_is_419s (${KB:0:16}: process_one_task is untouched)" || fail "cu_kernel_region_sha" "sha ${KB:0:16} != $KERNEL_SHA_419"
[[ -f "$PREV_CU" ]] || PREV_CU="$(find "$SEARCH_ROOT" -name 426_kernel_maxd16.cu 2>/dev/null | head -1)"
if [[ -n "$PREV_CU" && -f "$PREV_CU" ]]; then
  cu_code_region "$PREV_CU" > "/tmp/${REV}_prev_code.cu"
  CR_=$(diff "/tmp/${REV}_prev_code.cu" "/tmp/${REV}_cur_code.cu" | grep -c '^<' || true); CA_=$(diff "/tmp/${REV}_prev_code.cu" "/tmp/${REV}_cur_code.cu" | grep -c '^>' || true)
  [[ "$CR_" == "$CU_DIFF_REMOVED" && "$CA_" == "$CU_DIFF_ADDED" ]] && pass "cu_diff_fingerprint_vs_426 (removed=$CR_ added=$CA_ code lines, comments aside; $PREV_CU)" || fail "cu_diff_fingerprint_vs_426" "removed=$CR_ added=$CA_, expected $CU_DIFF_REMOVED/$CU_DIFF_ADDED"
else info "cu_diff_fingerprint_vs_426" "skipped (426 .cu not found)"; fi
grep -q "rev${REV} " "$CU_SRC" && pass "cu_header_note_present" || fail "cu_header_note_present" "no rev${REV} note"
grep -q "static uint64_t process_queue_mrv(" "$CU_SRC" && grep -q "__global__ void kernel_qmrv_gpu(" "$CU_SRC" && pass "cu_qmrv_search_and_kernel_present" || fail "cu_qmrv_present" "process_queue_mrv / kernel_qmrv_gpu missing"
# CPU builds (the rowscan and the CPU equalities need them; nothing here touches the GPU)
"$GCC" -O2 -fopenmp -x c -o "$CPU_BIN" "$CU_SRC" -lm > "/tmp/${REV}_gcc.log" 2>&1; [[ -x "$CPU_BIN" ]] && pass "cpu_build[$CPU_BIN]" || fail "cpu_build" "$(grep -i error "/tmp/${REV}_gcc.log" | head -3)"
declare -a VARIANTS=()
for v in $VARIANT_LIST; do
  if [[ -z "$(vflags "$v")" && "$v" != "k8" ]]; then fail "variant[$v]" "unknown variant name"; continue; fi
  if [[ "$v" != "k8" ]]; then # shellcheck disable=SC2046
    "$GCC" -O2 -fopenmp -x c $(vflags "$v") -o "$(vcpu "$v")" "$CU_SRC" -lm > "/tmp/${REV}_gcc_$v.log" 2>&1
    [[ -x "$(vcpu "$v")" ]] || { fail "cpu_build[$v]" "$(grep -i error "/tmp/${REV}_gcc_$v.log" | head -3)"; continue; }
  fi
  VARIANTS+=("$v")
done
[[ "${#VARIANTS[@]}" -ge 1 ]] && pass "cpu_build_variants[${VARIANTS[*]}]" || fail "cpu_build_variants" "no variant built"
# every input, located before anything runs
IN21="${IN21:-$(locate 'constellations_N21_6.bin.soa_ref_361.bin.*sched394f.bin')}"
IN22="${IN22:-$(locate 'constellations_N22_7.bin.soa_ref_361.bin.*sched394f.bin')}"
IN25="${IN25:-$(locate 'constellations_N25_7.bin.soa_ref_361.bin.*sched394f.bin')}"
SLB="${SLB:-$(locate '419_n25_sliceB_307200.bin')}"; SLC="${SLC:-$(locate '419_n25_sliceC_1024.bin')}"; SLT="${SLT:-$(locate '419_n25_sliceT_1024.bin')}"
for pair in "N21_sched:$IN21" "N22_sched:$IN22" "sliceB:$SLB" "sliceC:$SLC" "sliceT:$SLT"; do nm="${pair%%:*}"; p="${pair#*:}"
  [[ -n "$p" && -s "$p" ]] && pass "input_located[$nm] $p ($(nrec "$p") records)" || fail "input_located[$nm]" "not found under $SEARCH_ROOT (set ${nm}=<path>: IN21 / IN22 / SLB / SLC / SLT)"; done
if [[ -n "$IN25" && -s "$IN25" ]]; then pass "input_located[N25_sched] $IN25 ($(nrec "$IN25") records)"; else info "input_located[N25_sched]" "not found: the rowscan at N=25 runs on slice B only (423_rows_scan covered the whole input)"; fi
G_HERE=0
if [[ "$RUN_G" == "1" ]]; then
  if [[ -s rev386_validation_helpers.py && -s constellations_N21_6.bin && -n "$(ls constellations_N21_6.bin.soa_ref_361.bin.*sched394f.bin 2>/dev/null | head -1)" ]]; then G_HERE=1; pass "g_path_prerequisites_here (helper module and N=21 inputs: G21 will run)"
  else info "g_path_prerequisites" "rev386_validation_helpers.py / constellations_N21_6.bin* are not in this directory: G21 (-g 21 21) is skipped -- -g would start building inputs here"; fi
fi
FREE_GB="$(df -BG . | awk 'NR==2{gsub("G","",$4); print $4}')"; [[ "${FREE_GB:-0}" -ge 8 ]] && pass "disk_free_${FREE_GB}G" || fail "disk" "only ${FREE_GB} GB free (the per-record files of N=22 need 0.5 GB while the run lasts)"
if [[ "$FAIL" -gt 0 ]]; then echo; echo "===== ${REV} static summary ====="; echo "OK=$PASS FAIL=$FAIL"; for c in "${FAILED_CHECKS[@]}"; do echo "  - $c"; done; exit 1; fi
if [[ "$STATIC_ONLY" == "1" ]]; then echo; echo "===== ${REV} STATIC_ONLY ====="; echo "OK=$PASS FAIL=$FAIL"; exit 0; fi

# ---------------------------------------------------------------------
# 2. Build, ptxas (S1), SASS (S2-S9), codon (CB)
# ---------------------------------------------------------------------
mkdir -p "$LOGDIR/sass" "$LOGDIR/bins" "$LOGDIR/cpu" "$CRLOG"; pass "logdir_created[$LOGDIR]"
{ echo "=== $REV env (pre) $(date -Is) ==="; uname -a; nvidia-smi 2>&1; df -h . 2>&1; free -g 2>&1; } > "$LOGDIR/00_env_pre.txt" 2>&1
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
declare -a GPU_VARIANTS=()
if [[ "$SKIP_BUILD" == "1" ]]; then
  [[ -x "$CU_BIN" ]] && pass "existing_binary_used[$CU_BIN] (SKIP_BUILD=1)" || { fail "binaries_missing" "$CU_BIN absent and SKIP_BUILD=1"; summary_exit; }
  for v in "${VARIANTS[@]}"; do [[ -x "$(vbin "$v")" ]] && GPU_VARIANTS+=("$v") || fail "variant_binary_missing[$v]" "$(vbin "$v") absent and SKIP_BUILD=1"; done
else
  rm -f "$CU_BIN"; "$NVCC" -O3 -arch="$ARCH" -lineinfo -Xptxas -v -o "$CU_BIN" "$CU_SRC" -lcuda > "$LOGDIR/05_nvcc_${REV}.log" 2>&1
  [[ -x "$CU_BIN" ]] && pass "nvcc_build[$CU_BIN]" || { fail "nvcc_build" "$(grep -i error "$LOGDIR/05_nvcc_${REV}.log" | head -3)"; summary_exit; }
  for pair in 402:160 403:160 423:176 424:184 425:192; do IFS=: read -r L want <<< "$pair"; ptx_stats "kernel_dfs_iter_gpu_maxd16ILi${L}E" "$LOGDIR/05_nvcc_${REV}.log"
    [[ "$FR" == "$want" && "$SP" == "0 bytes spill stores, 0 bytes spill loads" && "${RG:-99}" -le 44 ]] && pass "S1_ptxas_L${L}_frame${want}_spill0_regs${RG}" || fail "S1_ptxas_L${L}" "frame=${FR}B regs=${RG} ${SP} (expected $want / 0 / <= 44)"; done
  ptx_stats "kernel_queue_gpu" "$LOGDIR/05_nvcc_${REV}.log"
  [[ "$FR" == "192" && "$SP" == "0 bytes spill stores, 0 bytes spill loads" ]] && pass "S1_ptxas_queue_frame192_spill0_regs${RG} (426: 192 / 47)" || { fail "S1_ptxas_queue" "frame=${FR:-?}B regs=${RG:-?} ${SP:-no ptxas line}"; summary_exit; }
  for v in "${VARIANTS[@]}"; do
    if [[ "$v" == "k8" ]]; then GPU_VARIANTS+=("$v"); continue; fi
    rm -f "$(vbin "$v")" # shellcheck disable=SC2046
    "$NVCC" -O3 -arch="$ARCH" -lineinfo -Xptxas -v $(vflags "$v") -o "$(vbin "$v")" "$CU_SRC" -lcuda > "$LOGDIR/05_nvcc_${REV}_$v.log" 2>&1
    [[ -x "$(vbin "$v")" ]] && { pass "nvcc_build[$(vbin "$v")] ($(vflags "$v"))"; GPU_VARIANTS+=("$v"); } || fail "nvcc_build[$v]" "$(grep -i error "$LOGDIR/05_nvcc_${REV}_$v.log" | head -3)"
  done
fi
[[ "${#GPU_VARIANTS[@]}" -ge 1 ]] || { fail "no_gpu_variant" "nothing to run"; summary_exit; }
"$CUOBJDUMP" -sass "./$CU_BIN" > "$LOGDIR/sass/${CU_BIN}.txt" 2>&1
if [[ "$SASS_CHECK" == "1" ]]; then
for trip in "kernel_dfs_iter_gpu_maxd16ILi402E:821302f227dcd160:446:S2_402" "kernel_dfs_iter_gpu_maxd16ILi403E:e940cb96e5e65fc4:445:S3_403" "kernel_dfs_iter_gpu_maxd16ILi423E:c8316e183df391d7:447:S4_423" "kernel_dfs_iter_gpu_maxd16ILi424E:f60ecee7eab9450b:447:S5_424" "kernel_dfs_iter_gpu_maxd16ILi425E:4e3b9e8f0366db1a:454:S6_425" "kernel_queue_gpu:66d7b91957692186:355:S8_queue"; do IFS=: read -r fn want wreal tag <<< "$trip"
  read -r N_SHA N_REAL N_LOOP N_TOT <<< "$(sass_stat "$LOGDIR/sass/${CU_BIN}.txt" "$fn" LDL.64)"
  [[ "$N_SHA" == "$want" && "$N_REAL" == "$wreal" ]] && pass "${tag}_sass_is_426s (sha $N_SHA, real $N_REAL)" || { fail "${tag}_sass_differs_from_426" "sha $N_SHA real $N_REAL, recorded $want / $wreal -- the production kernels moved: stop"; summary_exit; }
done
for trip in "kernel_refill_gpu:1fa851e7544fbab9:S7_refill" "kernel_mrv_gpu:500eb8a37ec40f49:S7_mrv"; do IFS=: read -r fn want tag <<< "$trip"
  read -r N_SHA N_REAL N_LOOP N_TOT <<< "$(sass_stat "$LOGDIR/sass/${CU_BIN}.txt" "$fn" LDL)"; [[ "$N_SHA" == "$want" ]] && pass "${tag}_sass_is_426s (sha $N_SHA)" || info "${tag}_sass" "sha $N_SHA, recorded $want (not on the -g path)"; done
fi
for v in "${GPU_VARIANTS[@]}"; do
  d="$LOGDIR/sass/${CU_BIN}.txt"; lg="$LOGDIR/05_nvcc_${REV}.log"
  if [[ "$v" != "k8" ]]; then "$CUOBJDUMP" -sass "./$(vbin "$v")" > "/tmp/${REV}_sass_$v.txt" 2>&1; d="/tmp/${REV}_sass_$v.txt"; lg="$LOGDIR/05_nvcc_${REV}_$v.log"; fi
  sass_fn "$d" "kernel_qmrv_gpu" > "$LOGDIR/sass/qmrv_$v.txt"
  read -r N_SHA N_REAL N_LOOP N_TOT <<< "$(sass_stat "$d" "kernel_qmrv_gpu" LDL)"
  FR=""; RG=""; SP=""; [[ -f "$lg" ]] && ptx_stats "kernel_qmrv_gpu" "$lg"
  info "S9_qmrv[$v]" "sha $N_SHA, real $N_REAL instructions, shortest loop with a local load $N_LOOP, frame ${FR:-?} B, ${SP:-?}, registers ${RG:-?} ($(vflags "$v"))"
done
if [[ "$G_HERE" == "1" && "$SKIP_BUILD" != "1" ]]; then rm -f "$PY_BIN"; "$CODON" build -release "$PY_SRC" > "$LOGDIR/06_codon_${REV}.log" 2>&1
  [[ -x "$PY_BIN" ]] && pass "CB_codon_build[$PY_BIN]" || { fail "CB_codon_build" "$(tail -3 "$LOGDIR/06_codon_${REV}.log")"; G_HERE=0; }; fi

# ---------------------------------------------------------------------
# 3. CPU gates: rowscan (RS), per-record equality (Y2, Y2v)
# ---------------------------------------------------------------------
banner "CPU gates"
rowscan() { # tag N input
  local out; out="$(NQ_LOGIC=rowscan "./$CPU_BIN" "$2" "$3" /dev/null 2> "$LOGDIR/cpu/rowscan_$1.err" | grep '^\[rowscan-done\]')"
  echo "$out" > "$LOGDIR/cpu/rowscan_$1.txt"
  if [[ "$out" == *"verdict=OK"* ]]; then pass "RS_$1 ($(echo "$out" | grep -o 'records=[0-9]*\|min_rows=[0-9]*\|max_rows=[0-9]*\|max_pos=[0-9]*\|cover_exceeds_rows=[0-9]*' | tr '\n' ' '))"
  else fail "RS_$1" "${out:-no rowscan line (see $LOGDIR/cpu/rowscan_$1.err)} -- the mrv counting rule does not hold on this input: qmrv must not run on it"; return 1; fi
}
RS_OK=1
rowscan "N21" 21 "$IN21" || RS_OK=0
rowscan "N22" 22 "$IN22" || RS_OK=0
if [[ -n "$IN25" && -s "$IN25" ]]; then rowscan "N${NSL}_whole_input" "$NSL" "$IN25" || RS_OK=0; fi
rowscan "sliceB" "$NSL" "$SLB" || RS_OK=0
rowscan "sliceT" "$NSL" "$SLT" || RS_OK=0
[[ "$RS_OK" == "1" ]] || summary_exit
cpu_run() { # logic bin N input out records
  NQ_LOGIC="$1" "./$2" "$3" "$4" "$5" "$6" > "$5.log" 2>&1; grep -q '^\[kernel-cputest-done\]' "$5.log" && [[ "$(stat -c %s "$5" 2>/dev/null)" == "$(( $6 * 8 ))" ]]
}
Y2_OK=1
for sl in C T; do src="$SLC"; [[ "$sl" == "T" ]] && src="$SLT"
  n="$CPU_CHECK_RECORDS"; [[ "$(nrec "$src")" -lt "$n" ]] && n="$(nrec "$src")"
  if cpu_run queue "$CPU_BIN" "$NSL" "$src" "$LOGDIR/cpu/ref_${sl}.bin" "$n" && cpu_run qmrv "$CPU_BIN" "$NSL" "$src" "$LOGDIR/cpu/qmrv_${sl}.bin" "$n"; then
    cmp -s "$LOGDIR/cpu/ref_${sl}.bin" "$LOGDIR/cpu/qmrv_${sl}.bin" && pass "Y2_cpu_qmrv_equals_queue_slice${sl} ($n records, per record; $(grep -o 'total_sum=[0-9]*' "$LOGDIR/cpu/ref_${sl}.bin.log"))" || { fail "Y2_cpu_qmrv_slice${sl}" "per-record results differ from the queue search"; Y2_OK=0; }
  else fail "Y2_cpu_run_slice${sl}" "a CPU run did not complete ($(tail -1 "$LOGDIR/cpu/qmrv_${sl}.bin.log" 2>/dev/null | cut -c1-160))"; Y2_OK=0; fi
done
[[ "$Y2_OK" == "1" ]] || summary_exit
declare -a RUNV=()
nv="$CPU_VARIANT_RECORDS"; [[ "$nv" -gt "$CPU_CHECK_RECORDS" ]] && nv="$CPU_CHECK_RECORDS"; [[ "$(nrec "$SLC")" -lt "$nv" ]] && nv="$(nrec "$SLC")"; head -c $(( nv * 8 )) "$LOGDIR/cpu/ref_C.bin" > "$LOGDIR/cpu/ref_C_head.bin"
for v in "${GPU_VARIANTS[@]}"; do
  if [[ "$v" == "k8" ]]; then RUNV+=("$v"); continue; fi
  if cpu_run qmrv "$(vcpu "$v")" "$NSL" "$SLC" "$LOGDIR/cpu/qmrv_C_$v.bin" "$nv" && cmp -s "$LOGDIR/cpu/ref_C_head.bin" "$LOGDIR/cpu/qmrv_C_$v.bin"; then pass "Y2v_cpu_variant_equals_queue[$v] ($nv records of slice C)"; RUNV+=("$v")
  else fail "Y2v_cpu_variant[$v]" "differs from the queue search on the CPU: not run on the GPU"; fi
done
[[ "${#RUNV[@]}" -ge 1 ]] || { fail "no_variant_left" "nothing to run on the GPU"; summary_exit; }

# ---------------------------------------------------------------------
# 4. GPU cells
# ---------------------------------------------------------------------
printf 'cell\tN\tlogic\tvariant\tmax_blocks\trecords\tkernel_ms\ttotal_sum\tresults_sha\trec_sha\tmean_w\ts_below_200w\tsm_mhz\tstart\n' > "$TSV"
declare -A C_MS C_OK C_PW C_REC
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
# run_cell TAG VARIANT|queue N INPUT EXPECT|- MB TIMEOUT ; optional globals: WANT_SHA (results.bin sha prefix), WANT_REC (per-record file to equal)
run_cell() {
  local tag="$1" var="$2" n="$3" in="$4" exp="$5" mb="$6" to="$7"
  local bin logic lg="$LOGDIR/cell_${tag}.log" out="$LOGDIR/bins/${tag}_results.bin" rec="$LOGDIR/bins/${tag}_rec.bin" ok=1
  if [[ "$var" == "queue" ]]; then bin="$CU_BIN"; logic="queue"; else bin="$(vbin "$var")"; logic="qmrv"; fi
  C_OK[$tag]=0; C_MS[$tag]=""; C_REC[$tag]="$rec"
  local apps; apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr -d ' ')"
  if [[ -n "$apps" ]]; then fail "${tag}_gpu_empty_before" "compute process(es) present: $apps"; WANT_SHA=""; WANT_REC=""; return 1; fi
  echo "time,sm_mhz,mem_mhz,power_w,temp_c,util_pct" > "$LOGDIR/clk_${tag}.tsv"
  ( while true; do nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader,nounits 2>/dev/null; sleep "$CLK_INTERVAL"; done ) >> "$LOGDIR/clk_${tag}.tsv" 2>/dev/null &
  local clkpid=$! start; start="$(date -Is)"
  local -a args=("$n" "$in" "$out"); [[ "$exp" != "-" ]] && args+=("$exp")
  rm -f "$out" "$rec"
  env -u NQ_PAD_MB -u NQ_CARVEOUT -u NQ_EXTRA_CTX -u NQ_LAYOUT -u NQ_BLOCK NQ_MAX_BLOCKS="$mb" NQ_LOGIC="$logic" NQ_HELPER_CTX=1 NQ_HELPER_MB=128 NQ_REC_OUT="$rec" \
    timeout --signal=TERM --kill-after=60s "$to" "./$bin" "${args[@]}" > "$lg" 2>&1; local rc=$?
  kill "$clkpid" 2>/dev/null; wait "$clkpid" 2>/dev/null || true
  local kms tot recs logv sha rsha pw lo mhz secs
  kms="$(grep -o 'kernel_ms=[0-9.]*' "$lg" | head -1 | cut -d= -f2)"; tot="$(grep -o 'total_sum=[0-9]*' "$lg" | head -1 | cut -d= -f2)"; recs="$(grep -o 'records=[0-9]*' "$lg" | head -1 | cut -d= -f2)"
  logv="$(grep -o '\[gpu-logic\] N=[0-9]* requested=[a-z0-9]* logic=[a-z]*' "$lg" | head -1 | grep -o 'logic=[a-z]*' | cut -d= -f2)"
  sha="$(sha256sum "$out" 2>/dev/null | cut -c1-16)"; rsha="$(sha256sum "$rec" 2>/dev/null | cut -c1-16)"
  read -r pw lo mhz secs <<< "$(power_of "$LOGDIR/clk_${tag}.tsv")"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$tag" "$n" "${logv:-?}" "$var" "$mb" "${recs:-?}" "${kms:-?}" "${tot:-?}" "${sha:-?}" "${rsha:-?}" "$pw" "$lo" "$mhz" "$start" >> "$TSV"
  if [[ "$rc" != "0" || -z "$kms" ]]; then fail "${tag}_run" "rc=$rc ($( [[ "$rc" == "124" ]] && echo timeout || tail -2 "$lg" | tr '\n' ' ' | cut -c1-200))"; WANT_SHA=""; WANT_REC=""; return 1; fi
  [[ "${logv:-}" == "$logic" ]] || { fail "${tag}_logic" "logic=${logv:-?}, wanted $logic"; ok=0; }
  grep -q "\[gpu-config\] BLOCK=32 MAX_BLOCKS=${mb} " "$lg" && grep -q 'helpers=1' "$lg" || { fail "${tag}_config" "$(grep -o '\[gpu-config\].*' "$lg" | head -1)"; ok=0; }
  grep -q "claims=$(( ${recs:-0} + 32 * mb )) " "$lg" || { fail "${tag}_claims" "$(grep -o '\[gpu-queue\] claims.*' "$lg" | head -1)"; ok=0; }
  if [[ "$exp" != "-" ]]; then { grep -q '\[gpu-run-correctness\] MATCH' "$lg" && [[ "$tot" == "$exp" ]]; } || { fail "${tag}_total" "total_sum=${tot:-?} expected $exp"; ok=0; }; fi
  if [[ -n "${WANT_SHA:-}" ]]; then [[ "$sha" == "$WANT_SHA"* ]] || { fail "${tag}_per_thread_results" "results.bin sha ${sha:-?} != $WANT_SHA"; ok=0; }; fi
  if [[ -n "${WANT_REC:-}" ]]; then cmp -s "$rec" "$WANT_REC" || { fail "${tag}_per_record_results" "the per-record file differs from $(basename "$WANT_REC")"; ok=0; }; fi
  if [[ "$ok" == "1" ]]; then
    pass "${tag} [$var, N=$n, MAX_BLOCKS $mb] kernel_ms=$kms ($(hms "$kms"))${exp:+ total_sum=$tot}${WANT_SHA:+ results.bin sha ${sha:0:8}}${WANT_REC:+ per record == $(basename "$WANT_REC" _rec.bin)} | ${pw} W mean, ${lo} s below 200 W, SM ${mhz} MHz"
    C_OK[$tag]=1; C_MS[$tag]="$kms"; C_PW[$tag]="$pw"
  fi
  WANT_SHA=""; WANT_REC=""
  [[ "$ok" == "1" ]]
}
WANT_SHA=""; WANT_REC=""

banner "N=21: the queue anchor and the variants (MAX_BLOCKS 960)"
WANT_SHA="$BINSHA21"; run_cell Q21 queue 21 "$IN21" "$ORACLE21" 960 "$TO21" || { info "ADOPTION" "NOT adopted -- the anchor cell failed"; summary_exit; }
declare -a RANK=()      # "ms variant mb"
for v in "${RUNV[@]}"; do
  WANT_SHA="$BINSHA21"; WANT_REC="${C_REC[Q21]}"
  if run_cell "V_$v" "$v" 21 "$IN21" "$ORACLE21" 960 "$TO21"; then RANK+=("${C_MS[V_$v]} $v 960"); info "V_$v / Q21" "$(ratio "${C_MS[V_$v]}" "${C_MS[Q21]}")"; fi
  rm -f "${C_REC[V_$v]}"
done
[[ "${#RANK[@]}" -ge 1 ]] || { info "ADOPTION" "NOT adopted -- no variant passed at N=21"; summary_exit; }
BEST_FR="$(printf '%s\n' "${RANK[@]}" | sort -n | while read -r ms v mb; do [[ "$(vkind "$v")" == "fr" ]] && { echo "$v"; break; }; done)"
if [[ -n "$BEST_FR" ]]; then
  WANT_REC="${C_REC[Q21]}"
  if run_cell "V_${BEST_FR}_mb1280" "$BEST_FR" 21 "$IN21" "$ORACLE21" 1280 "$TO21"; then RANK+=("${C_MS[V_${BEST_FR}_mb1280]} $BEST_FR 1280")
    r="$(ratio "${C_MS[V_${BEST_FR}_mb1280]}" "${C_MS[V_$BEST_FR]}")"; info "P6_mb1280_over_mb960[$BEST_FR]" "$r (stated <= 0.97; refuted >= 1.00)"; fi
  rm -f "${C_REC[V_${BEST_FR}_mb1280]}"
fi
run_cell Q21r queue 21 "$IN21" "$ORACLE21" 960 "$TO21" && info "Q21r / Q21" "$(ratio "${C_MS[Q21r]}" "${C_MS[Q21]}") (the same kernel twice: the noise of this session)"
rm -f "${C_REC[Q21r]}" "${C_REC[Q21]}"
echo "----- N=21 ranking (kernel_ms, variant, MAX_BLOCKS, ratio to Q21) -----"
printf '%s\n' "${RANK[@]}" | sort -n | while read -r ms v mb; do echo "  $ms  $v  $mb  $(ratio "$ms" "${C_MS[Q21]}")"; done | tee "$LOGDIR/8_rank21.txt"
read -r B21_MS B21_V B21_MB <<< "$(printf '%s\n' "${RANK[@]}" | sort -n | head -1)"
R21="$(ratio "$B21_MS" "${C_MS[Q21]}")"
if band "$R21" 0.60 0.95; then pass "P1_best_over_Q21_in_0.60_0.95 ($R21: $B21_V at MAX_BLOCKS $B21_MB)"; elif band "$R21" 1.00 99; then fail "P1_REFUTED_qmrv_not_faster_at_N21" "best / Q21 = $R21 ($B21_V)"; else info "P1_outside_statement" "best / Q21 = $R21 ($B21_V), stated 0.60 .. 0.95"; fi
b21tag="V_${B21_V}"; [[ "$B21_MB" == "1280" ]] && b21tag="V_${B21_V}_mb1280"
if [[ -n "${C_PW[$b21tag]:-}" ]]; then if [[ "${C_PW[$b21tag]}" -ge 240 ]]; then pass "P4_power_of_best_at_N21_${C_PW[$b21tag]}W_ge_240 (queue: ${C_PW[Q21]} W)"; elif [[ "${C_PW[$b21tag]}" -lt 200 ]]; then fail "P4_REFUTED_power_below_200W" "${C_PW[$b21tag]} W: the lanes are not busy"; else info "P4_outside_statement" "${C_PW[$b21tag]} W, stated >= 240"; fi; fi
if [[ -n "${C_MS[V_k8]:-}" && -n "${C_MS[V_k6]:-}" && -n "${C_MS[V_k4]:-}" ]]; then
  awk -v a="${C_MS[V_k8]}" -v b="${C_MS[V_k6]}" -v c="${C_MS[V_k4]}" 'BEGIN{exit !(a<=b && b<=c)}' && pass "P5_k8_le_k6_le_k4 (${C_MS[V_k8]} / ${C_MS[V_k6]} / ${C_MS[V_k4]})" || info "P5_order_not_as_stated" "k8 ${C_MS[V_k8]} / k6 ${C_MS[V_k6]} / k4 ${C_MS[V_k4]}"; fi
[[ -n "${C_MS[V_k8]:-}" && -n "${C_MS[V_k8f0]:-}" ]] && info "P5_k8f0_over_k8" "$(ratio "${C_MS[V_k8f0]}" "${C_MS[V_k8]}") (stated 1.03 .. 1.12)"
[[ -n "${C_MS[V_k8]:-}" && -n "${C_MS[V_k8p0]:-}" ]] && info "k8p0_over_k8" "$(ratio "${C_MS[V_k8p0]}" "${C_MS[V_k8]}") (no direction stated)"
[[ -n "${C_MS[V_k8]:-}" && -n "${C_MS[V_k8ck]:-}" ]] && info "k8ck_over_k8" "$(ratio "${C_MS[V_k8ck]}" "${C_MS[V_k8]}") (no direction stated)"
if [[ "$STOP_AFTER" == "screen" ]]; then info "ADOPTION" "not decided (STOP_AFTER=screen): the N=25 cells have not run"; summary_exit; fi

# candidates for N=25: the two fastest (variant, MAX_BLOCKS) pairs, plus the fastest of the other stack kind
declare -a CAND=()
while read -r ms v mb; do [[ "${#CAND[@]}" -lt 2 ]] && CAND+=("$v:$mb"); done < <(printf '%s\n' "${RANK[@]}" | sort -n)
kinds=""; for c in "${CAND[@]}"; do kinds+="$(vkind "${c%%:*}") "; done
for want in fr ck; do if [[ " $kinds " != *" $want "* ]]; then
  x="$(printf '%s\n' "${RANK[@]}" | sort -n | while read -r ms v mb; do [[ "$(vkind "$v")" == "$want" ]] && { echo "$v:$mb"; break; }; done)"; [[ -n "$x" ]] && CAND+=("$x"); fi; done
info "N25_candidates" "${CAND[*]}"

banner "N=$NSL slice B5 (every fifth record of slice B): queue, then the candidates"
SLB5="$LOGDIR/bins/${REV}_sliceB5.bin"
python3 - "$SLB" "$SLB5" <<'PYEOF'
import sys
d=open(sys.argv[1],'rb').read(); n=len(d)//28
open(sys.argv[2],'wb').write(b''.join(d[28*i:28*i+28] for i in range(0,n,5)))
PYEOF
[[ "$(nrec "$SLB5")" -gt 0 ]] && pass "sliceB5_built ($(nrec "$SLB5") records)" || { fail "sliceB5" "could not build"; summary_exit; }
run_cell QB5 queue "$NSL" "$SLB5" - 960 "$TOB5" || { info "ADOPTION" "NOT adopted -- the slice B5 anchor failed"; summary_exit; }
declare -a RANKB=()
for c in "${CAND[@]}"; do v="${c%%:*}"; mb="${c#*:}"; tag="B5_${v}_mb${mb}"
  WANT_REC="${C_REC[QB5]}"
  if run_cell "$tag" "$v" "$NSL" "$SLB5" - "$mb" "$TOB5"; then RANKB+=("${C_MS[$tag]} $v $mb"); info "$tag / QB5" "$(ratio "${C_MS[$tag]}" "${C_MS[QB5]}")"; fi
  rm -f "${C_REC[$tag]}"
done
[[ "${#RANKB[@]}" -ge 1 ]] || { info "ADOPTION" "NOT adopted -- no candidate passed on slice B5"; summary_exit; }
read -r BB_MS BB_V BB_MB <<< "$(printf '%s\n' "${RANKB[@]}" | sort -n | head -1)"
RB5="$(ratio "$BB_MS" "${C_MS[QB5]}")"
if band "$RB5" 0.50 0.85; then pass "P2_best_over_queue_on_sliceB5_in_0.50_0.85 ($RB5: $BB_V at MAX_BLOCKS $BB_MB)"; elif band "$RB5" 1.00 99; then fail "P2_REFUTED_qmrv_not_faster_at_N${NSL}" "best / QB5 = $RB5 ($BB_V)"; else info "P2_outside_statement" "best / QB5 = $RB5 ($BB_V), stated 0.50 .. 0.85"; fi
if [[ "$STOP_AFTER" == "b5" ]]; then info "ADOPTION" "not decided (STOP_AFTER=b5): slice B, slice T and N=22 have not run"; summary_exit; fi
if band "$RB5" 0.97 99; then info "ADOPTION" "NOT adopted -- best / queue on slice B5 = $RB5 (> 0.97): slice B, slice T and N=22 are not run. 426 stays production"; summary_exit; fi

banner "N=$NSL slice B ($(nrec "$SLB") records): $BB_V at MAX_BLOCKS $BB_MB"
[[ "$BB_MB" == "960" ]] && WANT_SHA="$BSHA"
DM_OK=0; RDM=""
if run_cell DM "$BB_V" "$NSL" "$SLB" "$B_TOTAL" "$BB_MB" "$TOB"; then DM_OK=1
  python3 - "${C_REC[DM]}" "${C_REC[QB5]}" <<'PYEOF' && pass "DM_every_fifth_record_equals_QB5 (the queue's per-record values on slice B5)" || fail "DM_vs_QB5" "per-record values differ"
import sys
a=open(sys.argv[1],'rb').read(); b=open(sys.argv[2],'rb').read(); n=len(a)//8
sys.exit(0 if b''.join(a[8*i:8*i+8] for i in range(0,n,5))==b else 1)
PYEOF
  RDM="$(ratio "${C_MS[DM]}" "$DQ960_MS")"; info "DM / 425's DQ960 ($DQ960_MS ms)" "$RDM"
  awk -v a="$RDM" -v b="$RB5" 'BEGIN{d=a-b; if (d<0) d=-d; exit !(d<=0.05)}' && pass "P3_sliceB_ratio_within_0.05_of_sliceB5 ($RDM against $RB5)" || info "P3_outside_statement" "slice B $RDM, slice B5 $RB5"
fi
rm -f "${C_REC[DM]}" "${C_REC[QB5]}"

banner "N=$NSL slice T ($(nrec "$SLT") records, one per thread): queue and $BB_V"
if run_cell QT queue "$NSL" "$SLT" - 960 "$TOT_"; then
  n="$CPU_CHECK_RECORDS"; [[ "$(nrec "$SLT")" -lt "$n" ]] && n="$(nrec "$SLT")"
  cmp -s <(head -c $(( n * 8 )) "${C_REC[QT]}") "$LOGDIR/cpu/ref_T.bin" && pass "QT_gpu_queue_equals_cpu_per_record (first $n records of slice T)" || fail "QT_gpu_vs_cpu" "the GPU's per-record values differ from the CPU's"
  ts="$(sha256sum "${C_REC[QT]}" | cut -c1-8)"; [[ "$ts" == "$TSHA_425" ]] && pass "QT_per_record_sha_is_425s ($ts)" || info "QT_per_record_sha" "$ts (425 recorded $TSHA_425 for its slice-T cell)"
  WANT_REC="${C_REC[QT]}"; run_cell MT "$BB_V" "$NSL" "$SLT" - "$BB_MB" "$TOT_"
fi
rm -f "${C_REC[QT]}" "${C_REC[MT]:-/nonexistent}"

banner "N=22: $BB_V at MAX_BLOCKS $BB_MB"
M22_OK=0; R22=""
[[ "$BB_MB" == "960" ]] && WANT_SHA="$BINSHA22"
if run_cell M22 "$BB_V" 22 "$IN22" "$ORACLE22" "$BB_MB" "$TO22"; then M22_OK=1; A22="$G22_MS"; A22L="426's G22 ($G22_MS ms, 11/20)"
  R22="$(ratio "${C_MS[M22]}" "$A22")"
  if [[ "$RUN_Q22" == "1" ]] || band "$R22" 0.97 1.03; then
    WANT_SHA="$BINSHA22"; WANT_REC="${C_REC[M22]}"
    if run_cell Q22 queue 22 "$IN22" "$ORACLE22" 960 "$TO22"; then A22="${C_MS[Q22]}"; A22L="Q22 of this session"; R22="$(ratio "${C_MS[M22]}" "$A22")"; fi
  fi
  info "M22 / $A22L" "$R22"
fi
rm -f "${C_REC[M22]:-/nonexistent}" "${C_REC[Q22]:-/nonexistent}"

if [[ "$G_HERE" == "1" && -x "$PY_BIN" ]]; then
  banner "G21: ./$PY_BIN -g 21 21 (the production path with the ${REV} binary: the queue search)"
  dlog="$CRLOG/dispatch.log"; before=0; [[ -f "$dlog" ]] && before="$(wc -l < "$dlog")"
  rm -f "$CRLOG/crunner_${CU_BIN}_N21.log" /tmp/crunner_N21_results.bin
  env -u NQ_PAD_MB -u NQ_CARVEOUT -u NQ_EXTRA_CTX -u NQ_LAYOUT -u NQ_LOGIC -u NQ_REC_OUT -u NQ_HELPER_CTX -u NQ_HELPER_MB -u NQ_MAX_BLOCKS -u NQ_BLOCK \
    timeout --signal=TERM --kill-after=60s "$TO21" "./$PY_BIN" -g 21 21 > "$LOGDIR/3_G21.stdout" 2>&1; rc=$?
  [[ -f "$dlog" ]] && tail -n +"$((before+1))" "$dlog" > "$LOGDIR/3_G21_dispatch.log"
  LG="$CRLOG/crunner_${CU_BIN}_N21.log"; cp "$LG" "$LOGDIR/3_G21.log" 2>/dev/null
  gk="$(grep -o 'kernel_ms=[0-9.]*' "$LG" 2>/dev/null | head -1 | cut -d= -f2)"; gs="$(sha256sum /tmp/crunner_N21_results.bin 2>/dev/null | cut -c1-16)"
  if [[ "$rc" == "0" ]] && grep -q 'logic=queue' "$LG" 2>/dev/null && grep -q '\[gpu-run-correctness\] MATCH' "$LG" && grep -q "NQ_LOGIC=queue" "$LOGDIR/3_G21_dispatch.log" 2>/dev/null && [[ "$gs" == "$BINSHA21" ]]; then
    pass "G21_production_path_with_${REV}_binary (rc 0, logic=queue, oracle MATCH, results.bin sha ${gs:0:8}, kernel_ms=$gk = $(ratio "$gk" "${C_MS[Q21]}") x Q21)"
  else fail "G21" "rc=$rc kernel_ms=${gk:-?} sha=${gs:-?} ($(tail -1 "$LOGDIR/3_G21.stdout" | tr -d '\r' | cut -c1-160))"; fi
fi

# ---------------------------------------------------------------------
# 5. Verdict
# ---------------------------------------------------------------------
banner "Results"; python3 - "$TSV" <<'PYEOF' | tee "$LOGDIR/9_cells.txt"
import sys
rows=[l.rstrip('\n').split('\t') for l in open(sys.argv[1])]
w=[max(len(r[i]) for r in rows if i<len(r)) for i in range(len(rows[0]))]
for r in rows: print('  '.join(c.ljust(w[i]) for i,c in enumerate(r)))
PYEOF
VFL="$(vflags "$BB_V")"; [[ -z "$VFL" ]] && VFL="(the defaults)"
a21="V_${BB_V}"; [[ "$BB_MB" == "1280" ]] && a21="V_${BB_V}_mb1280"; R21="$(ratio "${C_MS[$a21]:-0}" "${C_MS[Q21]}")"      # the N=21 ratio of THAT variant
if [[ "$HARDFAIL" -eq 0 && "$DM_OK" == "1" && "$M22_OK" == "1" ]] && band "$RDM" 0 0.95 && band "$R21" 0 1.00 && band "$R22" 0 1.00; then
  info "ADOPTION" "adoption rule MET: qmrv $BB_V $VFL at MAX_BLOCKS $BB_MB -- slice B $RDM x 425's DQ960, N=21 $R21 x Q21, N=22 $R22 x its anchor. 428 puts it on the -g path (N=21..25, oracle-gated)"
elif [[ "$HARDFAIL" -eq 0 && "$DM_OK" == "1" ]] && band "$RDM" 0 0.95; then
  info "ADOPTION" "NOT adopted by the rule -- N=$NSL gains (slice B $RDM) but N=21 ($R21) or N=22 (${R22:-not run}) does not: Suzuki decides (qmrv from N=24 / 25 up only is possible)"
else
  info "ADOPTION" "NOT adopted -- see the lines above (slice B ${RDM:-not run}, N=21 $R21, N=22 ${R22:-not run}, HARD failures $HARDFAIL). 426 stays production"
fi
echo "results: $TSV"
summary_exit
