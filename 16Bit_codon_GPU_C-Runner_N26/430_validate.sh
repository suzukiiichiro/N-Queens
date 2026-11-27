#!/usr/bin/env bash
# 430_validate.sh -- TRIAL (screening at N=21): where is the rest of qmrv's time? Nothing here changes production (429).
#
# WHERE 429 ENDED (2026-11-26, OK=73 FAIL=0): -g runs qmrv (k8f0) at 32 x 1280. N=21 54,072.320 ms, N=22 457,192.250 ms,
#   N=23 3,994,061.750 ms; results.bin sha (stride 40,960) cab51aa4 / 19f94ea9 / 4caccff2; 216 W.
#
#   S0 static: .py notes, tags, table entry (430 binary), 3/3 vs 429Py (when found); .cu kernel region sha == 419's; code region
#      vs 429's .cu 5 / 52 (when found); the defaults (K 8, FORCED 0, CKPT 0, POPLOOP 1, COVER 1); gcc builds of every variant;
#      every input located and the GPU free of compute processes BEFORE anything is built                                    HARD
#   S1 ptxas: five dfs instantiations, queue 192 B, qmrv 112 B, spill 0                                                       HARD
#   S2-S8 SASS of the dfs / queue kernels == 426's; S9 the default build's kernel_qmrv_gpu == 427's k8f0 (49c2399d, 652):
#      the anchor IS the production kernel                                                                                  HARD
#   S9v per variant: sha, instruction count, frame, registers (recorded; the listings go into the tarball)
#   Y2 CPU: the default build's qmrv == queue per record (first 64 records of the check input)                              HARD
#   Y2v CPU: every variant == queue on the same records (a variant that fails is not run on the GPU)                        HARD
#   A  the anchor: default build, BLOCK 32 x MAX_BLOCKS 1280, N=21: oracle, results.bin sha cab51aa4                        HARD
#   L_* the launch, default build: 32x1600, 64x640, 64x800, 64x960, 64x1120, 64x1280; A and the best of these with
#      NQ_CARVEOUT=0. V_* the variants at 32x1280: k7 k10 p2 p3 p4 c0. A2 = A again (the noise of the session).
#      C21 = the best variant at the best launch (when both beat A).
#      every cell: oracle, per-record file == A's (and results.bin sha cab51aa4 where the stride is 40,960)                 HARD
#   M22 the fastest N=21 cell's (variant, launch) at N=22 when it is <= 0.97 x A: oracle; against 429's G22 (457,192.25 ms).
#      A22 (production at N=22, 7.6 min) is run when M22 is within 3 % of that value, or RUN_A22=1.
#   M23 with RUN_23=1: the same at N=23 (about an hour), against 429's G23 (3,994,061.75 ms).
#
#   PRE-REGISTERED (fixed 2026-11-26, before any GPU run; the model behind them is in the .cu header note):
#     P1 32x1600 / A in 0.98 .. 1.02 (sm_86 keeps 16 blocks resident on an SM: the extra blocks only wait).
#     P2 64x640 / A in 0.98 .. 1.02 (the same 40,960 threads; the block shape alone).
#     P3 64x800 (20 warps / SM, 71.7 KB) / A in 0.93 .. 1.03; 64x1280 (32 warps, 114.7 KB) >= 1.00. Refuted: 64x1280 < 0.97.
#        No direction is stated for 24 and 28 warps.
#     P4 k7 and k10 both in 0.96 .. 1.06 x A.
#     P5 the best of p2 / p3 / p4 in 0.90 .. 0.99 x A. Refuted: >= 1.00.
#     P6 c0 >= 1.05 x A. Refuted: < 1.00.
#   RULE: fastest cell <= 0.97 x A at N=21 and M22 <= 0.97 x 429's G22, every HARD passed -> 431 makes that (variant,
#     launch) the default of the -g path and runs -g 21 23. Otherwise the axes are recorded as closed; 429 stays.
#
# USAGE (NQ_CRunner, AFTER the N=24 run has finished; any directory -- inputs are searched under $HOME; -g is not used):
#   STATIC_ONLY=1 bash 430_validate.sh        (no GPU work at all; safe while N=24 is running, but it does use CPU cores)
#   screen -S nq430; bash 430_validate.sh 2>&1 | tee 430_validate_stdout.log     (detach: Ctrl+A then D -- NOT Ctrl+Z)
#   about 50 min. VARIANT_LIST="p2 p3" / LAUNCH_LIST="64x800 64x960" restrict the cells; SKIP_BUILD=1 reuses binaries;
#   STOP_AFTER=screen stops before N=22; RUN_23=1 adds N=23; RUN_A22=1 forces the N=22 anchor.

set -u
REV="430"
SKIP_BUILD="${SKIP_BUILD:-0}"; STATIC_ONLY="${STATIC_ONLY:-0}"; STOP_AFTER="${STOP_AFTER:-}"; RUN_23="${RUN_23:-0}"; RUN_A22="${RUN_A22:-0}"
SEARCH_ROOT="${SEARCH_ROOT:-$HOME}"
PY_SRC="${PY_SRC:-430Py_kernel_maxd16_final.py}"
PREV_PY="${PREV_PY:-429Py_kernel_maxd16_final.py}"; PREV_CU="${PREV_CU:-429_kernel_maxd16.cu}"
CU_SRC="${CU_SRC:-430_kernel_maxd16.cu}"; CU_BIN="${CU_BIN:-430_kernel_maxd16}"; CPU_BIN="${CPU_BIN:-430_cpu}"
KERNEL_SHA_419="3b67e26c23bf3454"; QMRV_SHA_427="${QMRV_SHA_427:-49c2399d55c0f066}"; QMRV_REAL_427="${QMRV_REAL_427:-652}"
CU_DIFF_REMOVED="${CU_DIFF_REMOVED:-5}"; CU_DIFF_ADDED="${CU_DIFF_ADDED:-52}"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"; CUOBJDUMP="${CUOBJDUMP:-/usr/local/cuda/bin/cuobjdump}"; ARCH="${ARCH:-sm_86}"; GCC="${GCC:-gcc}"
CLK_INTERVAL="${CLK_INTERVAL:-5}"; SASS_CHECK="${SASS_CHECK:-1}"; CPU_CHECK_RECORDS="${CPU_CHECK_RECORDS:-64}"
ORACLE21="${ORACLE21:-314666222712}"; ORACLE22="${ORACLE22:-2691008701644}"; ORACLE23="${ORACLE23:-24233937684440}"
BINSHA21="${BINSHA21:-cab51aa4dedf725b}"; BINSHA22="${BINSHA22:-19f94ea93989ee04}"; BINSHA23="${BINSHA23:-4caccff2f1a02e31}"      # stride 40,960
G21_MS="${G21_MS:-54072.320}"; G22_MS="${G22_MS:-457192.25}"; G23_MS="${G23_MS:-3994061.75}"
TO21="${TO21:-15m}"; TO22="${TO22:-40m}"; TO23="${TO23:-4h}"
# variants: name:nvcc/gcc flags (base = the defaults = the main binary = 429's kernel)
ALL_VARIANTS=("base:" "k7:-DQMRV_K=7" "k10:-DQMRV_K=10" "k6:-DQMRV_K=6" "k9:-DQMRV_K=9" "k12:-DQMRV_K=12" "p0:-DQMRV_POPLOOP=0" "p2:-DQMRV_POPLOOP=2" "p3:-DQMRV_POPLOOP=3" "p4:-DQMRV_POPLOOP=4" "c0:-DQMRV_COVER=0")
VARIANT_LIST="${VARIANT_LIST:-k7 k10 p2 p3 p4 c0}"
LAUNCH_LIST="${LAUNCH_LIST:-32x1600 64x640 64x800 64x960 64x1120 64x1280}"      # BLOCKxMAX_BLOCKS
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
    rm -f "$LOGDIR"/bins/*_rec.bin 2>/dev/null     # large (N=22 per record: 230 MB); the shas are in the tsv
    find "$LOGDIR/bins" -name '*_results.bin' ! -name 'A_*' ! -name 'M22_*' ! -name 'M23_*' -delete 2>/dev/null
    TARBALL="${LOGDIR}.tar.gz"; tar czf "$TARBALL" "$LOGDIR" 2>/dev/null && echo "tarball: $TARBALL"
  fi
  echo; echo "===== ${REV} summary ====="; echo "OK=$PASS  FAIL=$FAIL  (HARD failures: $HARDFAIL)"
  if [[ "$FAIL" -gt 0 ]]; then echo "FAILED CHECKS (registered refutations are listed here too -- read the label):"; for c in "${FAILED_CHECKS[@]}"; do echo "  - $c"; done; exit 1; fi
  exit 0
}
vflags() { local v; for v in "${ALL_VARIANTS[@]}"; do [[ "${v%%:*}" == "$1" ]] && { echo "${v#*:}"; return; }; done; }
vknown() { local v; for v in "${ALL_VARIANTS[@]}"; do [[ "${v%%:*}" == "$1" ]] && return 0; done; return 1; }
vbin() { [[ "$1" == "base" ]] && echo "$CU_BIN" || echo "${REV}_qmrv_$1"; }
vcpu() { [[ "$1" == "base" ]] && echo "$CPU_BIN" || echo "${REV}_cpu_$1"; }
# locate <glob>: here first (newest), then anywhere under SEARCH_ROOT; prints an absolute path or nothing
locate() {
  local f; f="$(ls -t $1 2>/dev/null | head -1)"
  if [[ -n "$f" && -s "$f" ]]; then echo "$PWD/$f"; return; fi
  f="$(find "$SEARCH_ROOT" \( -type f -o -type l \) -name "$1" 2>/dev/null | while read -r x; do [[ -s "$x" ]] && { echo "$x"; break; }; done)"
  [[ -n "$f" ]] && echo "$f"
}
nrec() { echo $(( $(stat -L -c %s "$1" 2>/dev/null || echo 0) / 28 )); }
gpu_apps() { nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr -d ' ' | tr '\n' ' ' | sed 's/ *$//'; }

# ---------------------------------------------------------------------
# 1. Static (S0)
# ---------------------------------------------------------------------
for f in "$PY_SRC" "$CU_SRC"; do [[ -f "$f" ]] && pass "file_present[$f]" || fail "file_present[$f]" "missing"; done
[[ "$FAIL" -gt 0 ]] && { echo "OK=$PASS FAIL=$FAIL"; exit 1; }
if [[ "$STATIC_ONLY" != "1" ]]; then
  APPS="$(gpu_apps)"
  [[ -z "$APPS" ]] && pass "gpu_free_of_compute_processes" || { fail "gpu_busy" "compute process(es) on the GPU: $APPS -- is the N=24 run still going? 430 times kernels: run it on an empty GPU. Nothing was built or run"; echo "OK=$PASS FAIL=$FAIL"; exit 1; }
fi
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
grep -qF "CRunnerEntry(17,\"./${CU_BIN}\",\"NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 \"" "$CODE" && pass "source_table_entry_maxd17_${REV}_binary_NQ_LOGIC_qmrv_helper_prefix" || fail "source_table_entry" "table entry wrong"
grep -qE "^A10G_FINAL_DEFAULT_MAX_BLOCKS:int=1280\b" "$CODE" && pass "source_default_max_blocks_is_1280 (as 429: the -g path is not changed by this trial)" || fail "source_default_max_blocks" "default not 1280"
[[ -f "$PREV_PY" ]] || PREV_PY="$(find "$SEARCH_ROOT" -name 429Py_kernel_maxd16_final.py 2>/dev/null | head -1)"
if [[ -n "$PREV_PY" && -f "$PREV_PY" ]]; then
  py_code_region "$PREV_PY" > "/tmp/${REV}_prev_code.py"
  PR_=$(diff "/tmp/${REV}_prev_code.py" "$CODE" | grep -c '^<' || true); PA_=$(diff "/tmp/${REV}_prev_code.py" "$CODE" | grep -c '^>' || true)
  [[ "$PR_" == "3" && "$PA_" == "3" ]] && pass "py_diff_fingerprint_vs_429Py (removed=3 added=3 EXECUTABLE lines; $PREV_PY)" || fail "py_diff_fingerprint_vs_429Py" "removed=$PR_ added=$PA_, expected 3/3"
else info "py_diff_fingerprint_vs_429Py" "skipped (429Py not found)"; fi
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
[[ -f "$PREV_CU" ]] || PREV_CU="$(find "$SEARCH_ROOT" -name 429_kernel_maxd16.cu 2>/dev/null | head -1)"
if [[ -n "$PREV_CU" && -f "$PREV_CU" ]]; then
  cu_code_region "$PREV_CU" > "/tmp/${REV}_prev_code.cu"
  CR_=$(diff "/tmp/${REV}_prev_code.cu" "/tmp/${REV}_cur_code.cu" | grep -c '^<' || true); CA_=$(diff "/tmp/${REV}_prev_code.cu" "/tmp/${REV}_cur_code.cu" | grep -c '^>' || true)
  [[ "$CR_" == "$CU_DIFF_REMOVED" && "$CA_" == "$CU_DIFF_ADDED" ]] && pass "cu_diff_fingerprint_vs_429 (removed=$CR_ added=$CA_ code lines, comments aside; $PREV_CU)" || fail "cu_diff_fingerprint_vs_429" "removed=$CR_ added=$CA_, expected $CU_DIFF_REMOVED/$CU_DIFF_ADDED"
else info "cu_diff_fingerprint_vs_429" "skipped (429 .cu not found)"; fi
grep -qE '^#define QMRV_FORCED 0\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_K 8\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_CKPT 0\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_POPLOOP 1\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_COVER 1\b' "/tmp/${REV}_cur_code.cu" && pass "cu_qmrv_defaults_are_429s (K 8, FORCED 0, CKPT 0, POPLOOP 1, COVER 1)" || fail "cu_qmrv_defaults" "the defaults are not 429's"
grep -q "rev${REV} " "$CU_SRC" && pass "cu_header_note_present" || fail "cu_header_note_present" "no rev${REV} note"
"$GCC" -O2 -fopenmp -x c -o "$CPU_BIN" "$CU_SRC" -lm > "/tmp/${REV}_gcc.log" 2>&1; [[ -x "$CPU_BIN" ]] && pass "cpu_build[$CPU_BIN]" || fail "cpu_build" "$(grep -i error "/tmp/${REV}_gcc.log" | head -3)"
declare -a VARIANTS=()
for v in $VARIANT_LIST; do
  if ! vknown "$v" || [[ "$v" == "base" ]]; then fail "variant[$v]" "unknown variant name (base is always run)"; continue; fi
  # shellcheck disable=SC2046
  "$GCC" -O2 -fopenmp -x c $(vflags "$v") -o "$(vcpu "$v")" "$CU_SRC" -lm > "/tmp/${REV}_gcc_$v.log" 2>&1
  [[ -x "$(vcpu "$v")" ]] || { fail "cpu_build[$v]" "$(grep -i error "/tmp/${REV}_gcc_$v.log" | head -3)"; continue; }
  VARIANTS+=("$v")
done
pass "cpu_build_variants[${VARIANTS[*]:-none}]"
declare -a LAUNCHES=()
for l in $LAUNCH_LIST; do bk="${l%%x*}"; mb="${l#*x}"
  if [[ "$bk" =~ ^(32|64|128)$ && "$mb" =~ ^[0-9]+$ && $(( bk * mb )) -le 122880 && "$mb" -ge 1 ]]; then LAUNCHES+=("$l"); else fail "launch[$l]" "want BLOCKxMAX_BLOCKS with BLOCK 32 / 64 / 128 and at most 122,880 threads (48 warps / SM)"; fi
done
pass "launch_list[${LAUNCHES[*]:-none}]"
# every input, located before anything runs
IN21="${IN21:-$(locate 'constellations_N21_6.bin.soa_ref_361.bin.*sched394f.bin')}"
IN22="${IN22:-$(locate 'constellations_N22_7.bin.soa_ref_361.bin.*sched394f.bin')}"
IN23="${IN23:-$(locate 'constellations_N23_7.bin.soa_ref_361.bin.*sched394f.bin')}"
SLC="${SLC:-$(locate '419_n25_sliceC_1024.bin')}"
for pair in "IN21:$IN21" "IN22:$IN22"; do nm="${pair%%:*}"; p="${pair#*:}"
  [[ -n "$p" && -s "$p" ]] && pass "input_located[$nm] $p ($(nrec "$p") records)" || fail "input_located[$nm]" "not found under $SEARCH_ROOT (set $nm=<path>)"; done
if [[ "$RUN_23" == "1" ]]; then [[ -n "$IN23" && -s "$IN23" ]] && pass "input_located[IN23] $IN23 ($(nrec "$IN23") records)" || fail "input_located[IN23]" "RUN_23=1 but the N=23 input was not found (set IN23=<path>)"; fi
if [[ -n "$SLC" && -s "$SLC" ]]; then YN=25; YIN="$SLC"; pass "cpu_check_input[slice C of N=25] $SLC"; else YN=21; YIN="$IN21"; info "cpu_check_input" "slice C not found: the CPU equalities use the first $CPU_CHECK_RECORDS records of the N=21 input"; fi
FREE_GB="$(df -BG . | awk 'NR==2{gsub("G","",$4); print $4}')"; [[ "${FREE_GB:-0}" -ge 5 ]] && pass "disk_free_${FREE_GB}G" || fail "disk" "only ${FREE_GB} GB free (the per-record files of N=22 need 0.5 GB while the run lasts)"
if [[ "$FAIL" -gt 0 ]]; then echo; echo "===== ${REV} static summary ====="; echo "OK=$PASS FAIL=$FAIL"; for c in "${FAILED_CHECKS[@]}"; do echo "  - $c"; done; exit 1; fi

# ---------------------------------------------------------------------
# 2. CPU gates (Y2, Y2v) -- before any GPU build
# ---------------------------------------------------------------------
mkdir -p "$LOGDIR/sass" "$LOGDIR/bins" "$LOGDIR/cpu"; pass "logdir_created[$LOGDIR]"
banner "CPU gates"
cpu_run() { # logic bin N input out records
  NQ_LOGIC="$1" "./$2" "$3" "$4" "$5" "$6" > "$5.log" 2>&1; grep -q '^\[kernel-cputest-done\]' "$5.log" && [[ "$(stat -c %s "$5" 2>/dev/null)" == "$(( $6 * 8 ))" ]]
}
yn="$CPU_CHECK_RECORDS"; [[ "$(nrec "$YIN")" -lt "$yn" ]] && yn="$(nrec "$YIN")"
if cpu_run queue "$CPU_BIN" "$YN" "$YIN" "$LOGDIR/cpu/ref.bin" "$yn" && cpu_run qmrv "$CPU_BIN" "$YN" "$YIN" "$LOGDIR/cpu/qmrv_base.bin" "$yn" && cmp -s "$LOGDIR/cpu/ref.bin" "$LOGDIR/cpu/qmrv_base.bin"; then
  pass "Y2_cpu_qmrv_equals_queue ($yn records of the N=$YN check input, per record; $(grep -o 'total_sum=[0-9]*' "$LOGDIR/cpu/ref.bin.log"))"
else fail "Y2_cpu_qmrv" "the default build's qmrv differs from the queue search on the CPU, or a CPU run did not complete"; summary_exit; fi
declare -a RUNV=()
for v in "${VARIANTS[@]}"; do
  if cpu_run qmrv "$(vcpu "$v")" "$YN" "$YIN" "$LOGDIR/cpu/qmrv_$v.bin" "$yn" && cmp -s "$LOGDIR/cpu/ref.bin" "$LOGDIR/cpu/qmrv_$v.bin"; then pass "Y2v_cpu_variant_equals_queue[$v] ($yn records, $(vflags "$v"))"; RUNV+=("$v")
  else fail "Y2v_cpu_variant[$v]" "differs from the queue search on the CPU: not run on the GPU"; fi
done
if [[ "$STATIC_ONLY" == "1" ]]; then echo; echo "===== ${REV} STATIC_ONLY ====="; echo "OK=$PASS FAIL=$FAIL"; rm -rf "$LOGDIR"; [[ "$FAIL" -eq 0 ]]; exit $?; fi

# ---------------------------------------------------------------------
# 3. Build, ptxas (S1), SASS (S2-S9)
# ---------------------------------------------------------------------
{ echo "=== $REV env (pre) $(date -Is) ==="; uname -a; nvidia-smi 2>&1; df -h . 2>&1; free -g 2>&1; } > "$LOGDIR/00_env_pre.txt" 2>&1
[[ ! -x "$NVCC" ]] && NVCC="nvcc"; [[ ! -x "$CUOBJDUMP" ]] && CUOBJDUMP="cuobjdump"
ptx_stats() { FR="$(grep -A3 "$1" "$2" | grep -o '[0-9]* bytes stack frame' | head -1 | cut -d' ' -f1)"; SP="$(grep -A3 "$1" "$2" | grep -o '[0-9]* bytes spill stores, [0-9]* bytes spill loads' | head -1)"; RG="$(grep -A3 "$1" "$2" | grep -o 'Used [0-9]* registers' | head -1 | grep -o '[0-9]*')"; }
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
declare -a GPUV=()
if [[ "$SKIP_BUILD" == "1" ]]; then
  [[ -x "$CU_BIN" ]] && pass "existing_binary_used[$CU_BIN] (SKIP_BUILD=1)" || { fail "binaries_missing" "$CU_BIN absent and SKIP_BUILD=1"; summary_exit; }
  for v in "${RUNV[@]}"; do [[ -x "$(vbin "$v")" ]] && GPUV+=("$v") || fail "variant_binary_missing[$v]" "$(vbin "$v") absent and SKIP_BUILD=1"; done
else
  rm -f "$CU_BIN"; "$NVCC" -O3 -arch="$ARCH" -lineinfo -Xptxas -v -o "$CU_BIN" "$CU_SRC" -lcuda > "$LOGDIR/05_nvcc_${REV}.log" 2>&1
  [[ -x "$CU_BIN" ]] && pass "nvcc_build[$CU_BIN]" || { fail "nvcc_build" "$(grep -i error "$LOGDIR/05_nvcc_${REV}.log" | head -3)"; summary_exit; }
  L="$LOGDIR/05_nvcc_${REV}.log"
  for pair in 402:160 403:160 423:176 424:184 425:192; do IFS=: read -r LY want <<< "$pair"; ptx_stats "kernel_dfs_iter_gpu_maxd16ILi${LY}E" "$L"
    [[ "$FR" == "$want" && "$SP" == "0 bytes spill stores, 0 bytes spill loads" && "${RG:-99}" -le 44 ]] && pass "S1_ptxas_L${LY}_frame${want}_spill0_regs${RG}" || fail "S1_ptxas_L${LY}" "frame=${FR}B regs=${RG} ${SP} (expected $want / 0 / <= 44)"; done
  ptx_stats "kernel_queue_gpu" "$L"
  [[ "$FR" == "192" && "$SP" == "0 bytes spill stores, 0 bytes spill loads" ]] && pass "S1_ptxas_queue_frame192_spill0_regs${RG}" || fail "S1_ptxas_queue" "frame=${FR:-?}B regs=${RG:-?} ${SP:-no ptxas line}"
  ptx_stats "kernel_qmrv_gpu" "$L"
  [[ "$FR" == "112" && "$SP" == "0 bytes spill stores, 0 bytes spill loads" ]] && pass "S1_ptxas_qmrv_frame112_spill0_regs${RG} (427 k8f0: 112 / 47)" || { fail "S1_ptxas_qmrv" "frame=${FR:-?}B regs=${RG:-?} ${SP:-no ptxas line}"; summary_exit; }
  for v in "${RUNV[@]}"; do
    rm -f "$(vbin "$v")" # shellcheck disable=SC2046
    "$NVCC" -O3 -arch="$ARCH" -lineinfo -Xptxas -v $(vflags "$v") -o "$(vbin "$v")" "$CU_SRC" -lcuda > "$LOGDIR/05_nvcc_${REV}_$v.log" 2>&1
    [[ -x "$(vbin "$v")" ]] && { pass "nvcc_build[$(vbin "$v")] ($(vflags "$v"))"; GPUV+=("$v"); } || fail "nvcc_build[$v]" "$(grep -i error "$LOGDIR/05_nvcc_${REV}_$v.log" | head -3)"
  done
fi
"$CUOBJDUMP" -sass "./$CU_BIN" > "$LOGDIR/sass/${CU_BIN}.txt" 2>&1
if [[ "$SASS_CHECK" == "1" ]]; then
for trip in "kernel_dfs_iter_gpu_maxd16ILi402E:821302f227dcd160:446:S2_402" "kernel_dfs_iter_gpu_maxd16ILi403E:e940cb96e5e65fc4:445:S3_403" "kernel_dfs_iter_gpu_maxd16ILi423E:c8316e183df391d7:447:S4_423" "kernel_dfs_iter_gpu_maxd16ILi424E:f60ecee7eab9450b:447:S5_424" "kernel_dfs_iter_gpu_maxd16ILi425E:4e3b9e8f0366db1a:454:S6_425" "kernel_queue_gpu:66d7b91957692186:355:S8_queue"; do IFS=: read -r fn want wreal tag <<< "$trip"
  read -r N_SHA N_REAL N_LOOP N_TOT <<< "$(sass_stat "$LOGDIR/sass/${CU_BIN}.txt" "$fn" LDL.64)"
  [[ "$N_SHA" == "$want" && "$N_REAL" == "$wreal" ]] && pass "${tag}_sass_is_426s (sha $N_SHA, real $N_REAL)" || { fail "${tag}_sass_differs_from_426" "sha $N_SHA real $N_REAL, recorded $want / $wreal: stop"; summary_exit; }
done
read -r N_SHA N_REAL N_LOOP N_TOT <<< "$(sass_stat "$LOGDIR/sass/${CU_BIN}.txt" "kernel_qmrv_gpu" LDL)"
[[ "$N_SHA" == "$QMRV_SHA_427" && "$N_REAL" == "$QMRV_REAL_427" ]] && pass "S9_default_qmrv_sass_is_427s_k8f0 (sha $N_SHA, real $N_REAL: the anchor is the production kernel)" || { fail "S9_default_qmrv_sass_differs" "sha $N_SHA real $N_REAL, recorded $QMRV_SHA_427 / $QMRV_REAL_427 -- the default build is not the kernel 429 runs, so the anchor would not be production: stop"; summary_exit; }
fi
sass_fn "$LOGDIR/sass/${CU_BIN}.txt" "kernel_qmrv_gpu" > "$LOGDIR/sass/qmrv_base.txt"
for v in "${GPUV[@]}"; do
  "$CUOBJDUMP" -sass "./$(vbin "$v")" > "/tmp/${REV}_sass_$v.txt" 2>&1
  sass_fn "/tmp/${REV}_sass_$v.txt" "kernel_qmrv_gpu" > "$LOGDIR/sass/qmrv_$v.txt"
  read -r N_SHA N_REAL N_LOOP N_TOT <<< "$(sass_stat "/tmp/${REV}_sass_$v.txt" "kernel_qmrv_gpu" LDL)"
  FR=""; RG=""; SP=""; [[ -f "$LOGDIR/05_nvcc_${REV}_$v.log" ]] && ptx_stats "kernel_qmrv_gpu" "$LOGDIR/05_nvcc_${REV}_$v.log"
  info "S9v_qmrv[$v]" "sha $N_SHA, real $N_REAL instructions (base $QMRV_REAL_427), frame ${FR:-?} B, ${SP:-?}, registers ${RG:-?} ($(vflags "$v"))"
done

# ---------------------------------------------------------------------
# 4. GPU cells
# ---------------------------------------------------------------------
printf 'cell\tN\tvariant\tblock\tmax_blocks\tcarveout\trecords\tkernel_ms\ttotal_sum\tresults_sha\trec_sha\tmean_w\ts_below_200w\tsm_mhz\tstart\n' > "$TSV"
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
# run_cell TAG VARIANT N INPUT EXPECT BLOCK MB CARVEOUT|- TIMEOUT ; optional globals: WANT_SHA (results.bin sha prefix), WANT_REC (per-record file to equal)
run_cell() {
  local tag="$1" var="$2" n="$3" in="$4" exp="$5" bk="$6" mb="$7" co="$8" to="$9"
  local bin lg="$LOGDIR/cell_${tag}.log" out="$LOGDIR/bins/${tag}_results.bin" rec="$LOGDIR/bins/${tag}_rec.bin" ok=1
  bin="$(vbin "$var")"; C_OK[$tag]=0; C_MS[$tag]=""; C_REC[$tag]="$rec"
  local apps; apps="$(gpu_apps)"
  if [[ -n "$apps" ]]; then fail "${tag}_gpu_empty_before" "compute process(es) present: $apps"; WANT_SHA=""; WANT_REC=""; return 1; fi
  echo "time,sm_mhz,mem_mhz,power_w,temp_c,util_pct" > "$LOGDIR/clk_${tag}.tsv"
  ( while true; do nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader,nounits 2>/dev/null; sleep "$CLK_INTERVAL"; done ) >> "$LOGDIR/clk_${tag}.tsv" 2>/dev/null &
  local clkpid=$! start; start="$(date -Is)"
  local -a envs=(NQ_BLOCK="$bk" NQ_MAX_BLOCKS="$mb" NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 NQ_REC_OUT="$rec"); [[ "$co" != "-" ]] && envs+=(NQ_CARVEOUT="$co")
  rm -f "$out" "$rec"
  env -u NQ_PAD_MB -u NQ_CARVEOUT -u NQ_EXTRA_CTX -u NQ_LAYOUT "${envs[@]}" \
    timeout --signal=TERM --kill-after=60s "$to" "./$bin" "$n" "$in" "$out" "$exp" > "$lg" 2>&1; local rc=$?
  kill "$clkpid" 2>/dev/null; wait "$clkpid" 2>/dev/null || true
  local kms tot recs logv sha rsha pw lo mhz secs
  kms="$(grep -o 'kernel_ms=[0-9.]*' "$lg" | head -1 | cut -d= -f2)"; tot="$(grep -o 'total_sum=[0-9]*' "$lg" | head -1 | cut -d= -f2)"; recs="$(grep -o 'records=[0-9]*' "$lg" | head -1 | cut -d= -f2)"
  logv="$(grep -o '\[gpu-logic\] N=[0-9]* requested=[a-z0-9]* logic=[a-z]*' "$lg" | head -1 | grep -o 'logic=[a-z]*' | cut -d= -f2)"
  sha="$(sha256sum "$out" 2>/dev/null | cut -c1-16)"; rsha="$(sha256sum "$rec" 2>/dev/null | cut -c1-16)"
  read -r pw lo mhz secs <<< "$(power_of "$LOGDIR/clk_${tag}.tsv")"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$tag" "$n" "$var" "$bk" "$mb" "$co" "${recs:-?}" "${kms:-?}" "${tot:-?}" "${sha:-?}" "${rsha:-?}" "$pw" "$lo" "$mhz" "$start" >> "$TSV"
  if [[ "$rc" != "0" || -z "$kms" ]]; then fail "${tag}_run" "rc=$rc ($( [[ "$rc" == "124" ]] && echo timeout || tail -2 "$lg" | tr '\n' ' ' | cut -c1-200))"; WANT_SHA=""; WANT_REC=""; return 1; fi
  [[ "${logv:-}" == "qmrv" ]] || { fail "${tag}_logic" "logic=${logv:-?}, wanted qmrv"; ok=0; }
  grep -q "\[gpu-config\] BLOCK=${bk} MAX_BLOCKS=${mb} " "$lg" && grep -q 'helpers=1' "$lg" || { fail "${tag}_config" "$(grep -o '\[gpu-config\].*' "$lg" | head -1)"; ok=0; }
  grep -q "claims=$(( ${recs:-0} + bk * mb )) " "$lg" || { fail "${tag}_claims" "$(grep -o '\[gpu-queue\] claims.*' "$lg" | head -1)"; ok=0; }
  { grep -q '\[gpu-run-correctness\] MATCH' "$lg" && [[ "$tot" == "$exp" ]]; } || { fail "${tag}_total" "total_sum=${tot:-?} expected $exp"; ok=0; }
  if [[ -n "${WANT_SHA:-}" ]]; then [[ "$sha" == "$WANT_SHA"* ]] || { fail "${tag}_per_thread_results" "results.bin sha ${sha:-?} != $WANT_SHA"; ok=0; }; fi
  if [[ -n "${WANT_REC:-}" ]]; then cmp -s "$rec" "$WANT_REC" || { fail "${tag}_per_record_results" "the per-record file differs from $(basename "$WANT_REC")"; ok=0; }; fi
  if [[ "$ok" == "1" ]]; then
    pass "${tag} [$var, N=$n, ${bk}x${mb} = $(( bk * mb )) threads$( [[ "$co" != "-" ]] && echo ", carveout $co" )] kernel_ms=$kms ($(hms "$kms")) total_sum=$tot${WANT_SHA:+ results.bin sha ${sha:0:8}}${WANT_REC:+ per record == $(basename "$WANT_REC" _rec.bin)} | ${pw} W mean, ${lo} s below 200 W, SM ${mhz} MHz | $(grep -o '\[gpu-carveout\].*' "$lg" | head -1 | cut -c1-110)"
    C_OK[$tag]=1; C_MS[$tag]="$kms"; C_PW[$tag]="$pw"
  fi
  WANT_SHA=""; WANT_REC=""
  [[ "$ok" == "1" ]]
}
WANT_SHA=""; WANT_REC=""
rel() { ratio "${C_MS[$1]}" "${C_MS[A]}"; }

banner "N=21: the anchor (production: default build, 32 x 1280)"
WANT_SHA="$BINSHA21"; run_cell A base 21 "$IN21" "$ORACLE21" 32 1280 - "$TO21" || { info "VERDICT" "nothing decided -- the anchor cell failed"; summary_exit; }
info "A / 429's G21 ($G21_MS ms)" "$(ratio "${C_MS[A]}" "$G21_MS")"
declare -a RANK=()      # "ms variant block mb carveout tag"

banner "N=21: the launch (default build)"
declare -a LRANK=()
for l in "${LAUNCHES[@]}"; do bk="${l%%x*}"; mb="${l#*x}"; tag="L_$l"
  WANT_REC="${C_REC[A]}"; [[ $(( bk * mb )) -eq 40960 ]] && WANT_SHA="$BINSHA21"
  if run_cell "$tag" base 21 "$IN21" "$ORACLE21" "$bk" "$mb" - "$TO21"; then RANK+=("${C_MS[$tag]} base $bk $mb - $tag"); LRANK+=("${C_MS[$tag]} $bk $mb"); info "$tag / A" "$(rel "$tag")"; fi
  rm -f "${C_REC[$tag]}"
done
WANT_REC="${C_REC[A]}"; WANT_SHA="$BINSHA21"
if run_cell A_co0 base 21 "$IN21" "$ORACLE21" 32 1280 0 "$TO21"; then RANK+=("${C_MS[A_co0]} base 32 1280 0 A_co0"); info "A_co0 / A" "$(rel A_co0) (NQ_CARVEOUT=0: all of the unified cache to L1)"; fi
rm -f "${C_REC[A_co0]}"
BL_BK=32; BL_MB=1280; BL_MS="${C_MS[A]}"
if [[ "${#LRANK[@]}" -ge 1 ]]; then read -r x_ms x_bk x_mb <<< "$(printf '%s\n' "${LRANK[@]}" | sort -n | head -1)"
  if awk -v a="$x_ms" -v b="${C_MS[A]}" 'BEGIN{exit !(a<b)}'; then BL_BK="$x_bk"; BL_MB="$x_mb"; BL_MS="$x_ms"; fi
  tag="L_${x_bk}x${x_mb}_co0"; WANT_REC="${C_REC[A]}"
  if run_cell "$tag" base 21 "$IN21" "$ORACLE21" "$x_bk" "$x_mb" 0 "$TO21"; then RANK+=("${C_MS[$tag]} base $x_bk $x_mb 0 $tag"); info "$tag / L_${x_bk}x${x_mb}" "$(ratio "${C_MS[$tag]}" "$x_ms") (the fastest launch cell again with NQ_CARVEOUT=0)"; fi
  rm -f "${C_REC[$tag]}"
fi
info "best_launch" "${BL_BK}x${BL_MB} ($(ratio "$BL_MS" "${C_MS[A]}") x A)"
pr_band() { # label tag lo hi
  [[ -n "${C_MS[$2]:-}" ]] || { info "$1" "not measured (cell $2 did not pass)"; return; }
  local r; r="$(rel "$2")"; if band "$r" "$3" "$4"; then pass "$1 ($2 / A = $r, stated $3 .. $4)"; else info "$1_outside_statement" "$2 / A = $r, stated $3 .. $4"; fi
}
pr_band P1_resident_block_cap L_32x1600 0.98 1.02
pr_band P2_block_shape_alone L_64x640 0.98 1.02
pr_band P3_20_warps L_64x800 0.93 1.03
if [[ -n "${C_MS[L_64x1280]:-}" ]]; then r="$(rel L_64x1280)"
  if band "$r" 1.00 99; then pass "P3_32_warps_not_faster ($r, stated >= 1.00)"; elif band "$r" 0 0.9699; then fail "P3_REFUTED_32_warps_faster" "L_64x1280 / A = $r (< 0.97): L1 holds 114.7 KB of frames, or the frames are not what limits it"; else info "P3_32_warps_outside_statement" "$r, stated >= 1.00"; fi; fi

banner "N=21: the kernel variants (32 x 1280)"
declare -a VRANK=()
for v in "${GPUV[@]}"; do tag="V_$v"
  WANT_SHA="$BINSHA21"; WANT_REC="${C_REC[A]}"
  if run_cell "$tag" "$v" 21 "$IN21" "$ORACLE21" 32 1280 - "$TO21"; then RANK+=("${C_MS[$tag]} $v 32 1280 - $tag"); VRANK+=("${C_MS[$tag]} $v"); info "$tag / A" "$(rel "$tag")"; fi
  rm -f "${C_REC[$tag]}"
done
if run_cell A2 base 21 "$IN21" "$ORACLE21" 32 1280 - "$TO21"; then info "A2 / A" "$(rel A2) (the same cell twice: the noise of this session)"; fi
rm -f "${C_REC[A2]}"
[[ -n "${C_MS[V_k7]:-}" && -n "${C_MS[V_k10]:-}" ]] && { if band "$(rel V_k7)" 0.96 1.06 && band "$(rel V_k10)" 0.96 1.06; then pass "P4_K_axis_flat (k7 $(rel V_k7), k10 $(rel V_k10), stated 0.96 .. 1.06)"; else info "P4_outside_statement" "k7 $(rel V_k7), k10 $(rel V_k10), stated 0.96 .. 1.06"; fi; }
PB=""; for v in p2 p3 p4; do [[ -n "${C_MS[V_$v]:-}" ]] && { [[ -z "$PB" ]] || awk -v a="${C_MS[V_$v]}" -v b="${C_MS[V_$PB]}" 'BEGIN{exit !(a<b)}'; } && PB="$v"; done
if [[ -n "$PB" ]]; then r="$(rel "V_$PB")"
  if band "$r" 0.90 0.99; then pass "P5_straight_line_pop_in_0.90_0.99 ($PB: $r)"; elif band "$r" 1.00 99; then fail "P5_REFUTED_straight_line_pop_not_faster" "best of p2 / p3 / p4 = $PB at $r x A: the pop loop is not where the trip's time goes"; else info "P5_outside_statement" "$PB at $r x A, stated 0.90 .. 0.99"; fi; fi
if [[ -n "${C_MS[V_c0]:-}" ]]; then r="$(rel V_c0)"
  if band "$r" 1.05 99; then pass "P6_cover_test_pays ($r, stated >= 1.05)"; elif band "$r" 0 0.9999; then fail "P6_REFUTED_cover_test_costs_more_than_it_saves" "c0 / A = $r"; else info "P6_outside_statement" "$r, stated >= 1.05"; fi; fi
BV="base"; BV_MS="${C_MS[A]}"
if [[ "${#VRANK[@]}" -ge 1 ]]; then read -r x_ms x_v <<< "$(printf '%s\n' "${VRANK[@]}" | sort -n | head -1)"; awk -v a="$x_ms" -v b="${C_MS[A]}" 'BEGIN{exit !(a<b)}' && { BV="$x_v"; BV_MS="$x_ms"; }; fi
info "best_variant" "$BV ($(ratio "$BV_MS" "${C_MS[A]}") x A)"
if [[ "$BV" != "base" && ! ( "$BL_BK" == "32" && "$BL_MB" == "1280" ) ]]; then
  WANT_REC="${C_REC[A]}"
  if run_cell C21 "$BV" 21 "$IN21" "$ORACLE21" "$BL_BK" "$BL_MB" - "$TO21"; then RANK+=("${C_MS[C21]} $BV $BL_BK $BL_MB - C21"); info "C21 / A" "$(rel C21) (the product of the two alone would be $(awk -v a="$BV_MS" -v b="$BL_MS" -v c="${C_MS[A]}" 'BEGIN{printf "%.4f", a*b/c/c}'))"; fi
  rm -f "${C_REC[C21]}"
fi
rm -f "${C_REC[A]}"
echo "----- N=21 ranking (kernel_ms, variant, BLOCK, MAX_BLOCKS, carveout, cell, ratio to A) -----"
{ echo "  ${C_MS[A]}  base 32 1280 - A  1.0000"; printf '%s\n' "${RANK[@]:-}" | sort -n | while read -r ms v bk mb co tag; do [[ -n "$ms" ]] && echo "  $ms  $v $bk $mb $co $tag  $(ratio "$ms" "${C_MS[A]}")"; done; } | tee "$LOGDIR/8_rank21.txt"
B_MS="${C_MS[A]}"; B_V=base; B_BK=32; B_MB=1280; B_CO="-"; B_TAG=A
if [[ "${#RANK[@]}" -ge 1 ]]; then read -r x_ms x_v x_bk x_mb x_co x_tag <<< "$(printf '%s\n' "${RANK[@]}" | sort -n | head -1)"
  awk -v a="$x_ms" -v b="${C_MS[A]}" 'BEGIN{exit !(a<b)}' && { B_MS="$x_ms"; B_V="$x_v"; B_BK="$x_bk"; B_MB="$x_mb"; B_CO="$x_co"; B_TAG="$x_tag"; }; fi
R21="$(ratio "$B_MS" "${C_MS[A]}")"
BDESC="$B_V $( [[ -n "$(vflags "$B_V")" ]] && echo "($(vflags "$B_V")) " )at ${B_BK}x${B_MB}$( [[ "$B_CO" != "-" ]] && echo " NQ_CARVEOUT=$B_CO" )"
info "fastest_N21_cell" "$B_TAG: $BDESC = $R21 x A"
results_table() { banner "Results"; python3 - "$TSV" <<'PYEOF' | tee "$LOGDIR/9_cells.txt"
import sys
rows=[l.rstrip('\n').split('\t') for l in open(sys.argv[1])]
w=[max(len(r[i]) for r in rows if i<len(r)) for i in range(len(rows[0]))]
for r in rows: print('  '.join(c.ljust(w[i]) for i,c in enumerate(r)))
PYEOF
}
if [[ "$STOP_AFTER" == "screen" ]]; then results_table; info "VERDICT" "not decided (STOP_AFTER=screen): N=22 has not run. Fastest N=21 cell: $BDESC = $R21 x A"; summary_exit; fi
if ! band "$R21" 0 0.97; then results_table; info "VERDICT" "nothing to adopt -- the fastest N=21 cell is $R21 x A (> 0.97): N=22 is not run. These axes are closed for qmrv; 429 stays production (HARD failures: $HARDFAIL)"; summary_exit; fi

banner "N=22: $BDESC"
M22_OK=0; R22=""
[[ $(( B_BK * B_MB )) -eq 40960 ]] && WANT_SHA="$BINSHA22"
if run_cell M22 "$B_V" 22 "$IN22" "$ORACLE22" "$B_BK" "$B_MB" "$B_CO" "$TO22"; then M22_OK=1; A22="$G22_MS"; A22L="429's G22 ($G22_MS ms)"
  R22="$(ratio "${C_MS[M22]}" "$A22")"
  if [[ "$RUN_A22" == "1" ]] || band "$R22" 0.97 1.03; then
    WANT_SHA="$BINSHA22"; WANT_REC="${C_REC[M22]}"
    if run_cell A22 base 22 "$IN22" "$ORACLE22" 32 1280 - "$TO22"; then A22="${C_MS[A22]}"; A22L="A22 of this session"; R22="$(ratio "${C_MS[M22]}" "$A22")"; fi
  fi
  info "M22 / $A22L" "$R22 (N=21: $R21)"
fi
rm -f "${C_REC[M22]:-/nonexistent}" "${C_REC[A22]:-/nonexistent}"
R23=""
if [[ "$RUN_23" == "1" && "$M22_OK" == "1" ]]; then
  banner "N=23: $BDESC"
  [[ $(( B_BK * B_MB )) -eq 40960 ]] && WANT_SHA="$BINSHA23"
  if run_cell M23 "$B_V" 23 "$IN23" "$ORACLE23" "$B_BK" "$B_MB" "$B_CO" "$TO23"; then R23="$(ratio "${C_MS[M23]}" "$G23_MS")"; info "M23 / 429's G23 ($G23_MS ms)" "$R23"; fi
  rm -f "${C_REC[M23]:-/nonexistent}"
fi

# ---------------------------------------------------------------------
# 5. Verdict
# ---------------------------------------------------------------------
results_table
if [[ "$HARDFAIL" -eq 0 && "$M22_OK" == "1" ]] && band "$R22" 0 0.97; then
  info "VERDICT" "rule MET: $BDESC -- N=21 $R21 x A, N=22 $R22 x its anchor${R23:+, N=23 $R23 x the 429 G23}. 431 makes it the default of the -g path and runs -g 21 23"
else
  info "VERDICT" "NOT adopted -- $BDESC: N=21 $R21 x A, N=22 ${R22:-not run} (rule: <= 0.97 at both), HARD failures $HARDFAIL. 429 stays production"
fi
echo "results: $TSV"
summary_exit
