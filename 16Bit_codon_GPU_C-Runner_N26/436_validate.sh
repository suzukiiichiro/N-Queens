#!/usr/bin/env bash
# 436_validate.sh -- PRODUCTION SWITCH: the row slots centre first (QMRV_ORDER 1, C 8 by default) on the -g path.
#
# WHY: 435 (2026-12-01, OK=72) measured c8 at 0.8922 x production at N=21 and 0.9160 x 431's G22 at N=22, every cell with the
#   oracle and production's results.bin, and the time ratio within 0.6 % of the trip ratio counted on the CPU.
#
#   S0 static: the .py's 436 note, tags, table entry, 3/3 vs 435Py (when found); .cu kernel region sha == 419's, code region
#      1/1 vs 435's .cu (when found), qmrv defaults are 431's with QMRV_ORDER 1 / C 8; helper module and the inputs HERE   HARD
#   S1 ptxas / S2-S8 SASS of the 426 kernels / S9 kernel_qmrv_gpu == 435's c8 (sha 7acf5954, 697 instructions)             HARD
#   S10 the same source with -DQMRV_ORDER=0: kernel_qmrv_gpu == 431's (6bbf0c52, 663)                                      HARD
#   RS rowscan of the inputs; Y2 CPU qmrv (this default build) == queue on 64 records of slice C (when found)              HARD
#   G  ./436Py_kernel_maxd16_final -g 21 23 (about 57 min)
#      per N: logic=qmrv, poploop=2, order=1 c=8, dispatch names NQ_BLOCK=64 NQ_MAX_BLOCKS=1120 NQ_LOGIC=qmrv, 64 x 1120,
#      claims = records + 71,680, oracle MATCH, results.bin sha == 431's, faster than 431                                   HARD
#      P21 / P22: within 3 % of 435's c8 cells; P23: G23 / 431's G23 in 0.88 .. 0.94
#   ADOPTION: every HARD -> 436 is production (N=21 .. N=23 get new production values). Otherwise 434 stays.
#
# USAGE -- in the PRODUCTION directory (the one with the constellations_N2x_* inputs and rev386_validation_helpers.py):
#   bash 436_validate.sh 2>&1 | tee 436_validate_stdout.log          (inside screen; detach with Ctrl+A then D -- NOT Ctrl+Z)
#   about 1 h 5 min. STATIC_ONLY=1, SKIP_BUILD=1, NMAX=22 (about 10 min), TIMEOUT_DURATION=3h.

set -u
REV="436"
SKIP_BUILD="${SKIP_BUILD:-0}"; STATIC_ONLY="${STATIC_ONLY:-0}"; NMIN="${NMIN:-21}"; NMAX="${NMAX:-23}"; TIMEOUT_DURATION="${TIMEOUT_DURATION:-3h}"; SIDE="${SIDE:-0}"; D25="${D25:-0}"
SEARCH_ROOT="${SEARCH_ROOT:-$HOME}"
PY_SRC="${PY_SRC:-436Py_kernel_maxd16_final.py}"; PY_BIN="${PY_BIN:-${PY_SRC%.py}}"
PREV_PY="${PREV_PY:-435Py_kernel_maxd16_final.py}"; PREV_CU="${PREV_CU:-435_kernel_maxd16.cu}"
CU_SRC="${CU_SRC:-436_kernel_maxd16.cu}"; CU_BIN="${CU_BIN:-436_kernel_maxd16}"; CPU_BIN="${CPU_BIN:-436_cpu}"; P3_BIN="${P3_BIN:-436_qmrv_p3}"; O0_BIN="${O0_BIN:-436_qmrv_order0}"
CRLOG="${CRLOG:-436_crunner_logs}"; BK="${BK:-64}"; MB="${MB:-1120}"
KERNEL_SHA_419="3b67e26c23bf3454"; QMRV_SHA_427="${QMRV_SHA_C8:-7acf595459d4b7a3}"; QMRV_REAL_427="${QMRV_REAL_C8:-697}"; QMRV_SHA_431="${QMRV_SHA_P2:-6bbf0c52a0a8b55d}"; QMRV_REAL_431="${QMRV_REAL_P2:-663}"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"; CUOBJDUMP="${CUOBJDUMP:-/usr/local/cuda/bin/cuobjdump}"; CODON="${CODON:-codon}"; ARCH="${ARCH:-sm_86}"; GCC="${GCC:-gcc}"
CLK_INTERVAL="${CLK_INTERVAL:-5}"; THREADS="${THREADS:-$((BK * MB))}"; SASS_CHECK="${SASS_CHECK:-1}"; NSL="${NSL:-25}"
declare -A ORACLE=([21]="${ORACLE21:-314666222712}" [22]="${ORACLE22:-2691008701644}" [23]="${ORACLE23:-24233937684440}" [24]=227514171973736 [25]=2207893435808352)
declare -A PROD=([21]=44939.039 [22]=374752.969 [23]=3267238.000 [24]=29796346 [25]=728149056)          # 431 (qmrv p2, 64 x 1120) for 21..24; 419-r3 (dfs) for 25
declare -A C8MS=([21]=40212.430 [22]=343274.469)                                                                # 435: the c8 cells
declare -A BINSHA=([21]="${BINSHA21:-aaee8e8926b718e2}" [22]="${BINSHA22:-756cffdfaf5043e6}" [23]="${BINSHA23:-b56eeda55a03adae}")     # stride 71,680 (431)
declare -A STREAM=([21]="constellations_N21_6.bin" [22]="constellations_N22_7.bin" [23]="constellations_N23_7.bin" [24]="constellations_N24_7.bin" [25]="constellations_N25_7.bin")
V21_MS="${V21_MS:-45019.293}"; M22_MS="${M22_MS:-374836.781}"; DM427_MS="${DM427_MS:-1306407.25}"; B_TOTAL="${B_TOTAL:-6910807391840}"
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
    rm -f "$LOGDIR"/bins/*_rec.bin "$LOGDIR"/bins/*_sliceB5.bin 2>/dev/null     # large (N=22 per record: 230 MB); the shas are in the tsv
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
where() { find "$SEARCH_ROOT" -name "$1" -size +0 2>/dev/null | head -1 | xargs -r dirname; }
if [[ -s rev386_validation_helpers.py ]]; then pass "helper_module_here[rev386_validation_helpers.py]"; else fail "helper_module_here" "rev386_validation_helpers.py is not in this directory (found in: $(where rev386_validation_helpers.py)) -- run 436 in the production directory: copy $PY_SRC, $CU_SRC and this script there"; fi
declare -A INP
for n in $(seq "$NMIN" "$NMAX"); do
  s="${STREAM[$n]:-}"; in="$(ls -t ${s}.soa_ref_361.bin.*sched394f.bin 2>/dev/null | head -1)"
  if [[ -n "$s" && -s "$s" && -n "$in" && -s "$in" ]]; then INP[$n]="$in"; pass "inputs_here[N=$n] $s + $in ($(nrec "$in") records)"
  else fail "inputs_here[N=$n]" "need ${s:-?} and ${s:-?}.soa_ref_361.bin.*sched394f.bin in THIS directory (found in: $(where "${s}.soa_ref_361.bin.*sched394f.bin")) -- otherwise -g starts building the N=$n input here"; fi
done
[[ -n "${ORACLE[$NMAX]:-}" && "$NMIN" -ge 21 && "$NMAX" -le 25 && "$NMIN" -le "$NMAX" ]] && pass "range_N${NMIN}_N${NMAX}_supported" || fail "range" "NMIN=$NMIN NMAX=$NMAX must lie in 21..25 (qmrv has 18 row slots, N <= 25; -g must never reach N=26)"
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
[[ -f "$PREV_PY" ]] || PREV_PY="$(find "$SEARCH_ROOT" -name 435Py_kernel_maxd16_final.py 2>/dev/null | head -1)"
if [[ -n "$PREV_PY" && -f "$PREV_PY" ]]; then
  py_code_region "$PREV_PY" > "/tmp/${REV}_prev_code.py"
  PR_=$(diff "/tmp/${REV}_prev_code.py" "$CODE" | grep -c '^<' || true); PA_=$(diff "/tmp/${REV}_prev_code.py" "$CODE" | grep -c '^>' || true)
  [[ "$PR_" == "3" && "$PA_" == "3" ]] && pass "py_diff_fingerprint_vs_435Py (removed=3 added=3 EXECUTABLE lines: the two tags and the binary name; $PREV_PY)" || fail "py_diff_fingerprint_vs_435Py" "removed=$PR_ added=$PA_, expected 3/3"
else info "py_diff_fingerprint_vs_435Py" "skipped (435Py not found)"; fi
grep -qF 'sched_ready:str=f"{_crunner_filtered_fname(N,stream_fname)}.sched394f.bin"' "$CODE" && pass "source_takes_the_schedule_ordered_input_first (434)" || fail "source_sched_first" "the 434 change is not in the .py"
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
extract_kernel() { awk '/^static uint64_t process_one_task\(/{f=1} f{print} /^    results\[tid\] = thread_total;/{g=1} g&&/^}/{exit}' "$1"; }
cu_code_region "$CU_SRC" > "/tmp/${REV}_cur_code.cu"
KB="$(extract_kernel "/tmp/${REV}_cur_code.cu" | sha256sum | cut -d' ' -f1)"
[[ "$KB" == "$KERNEL_SHA_419"* ]] && pass "cu_kernel_region_sha_is_419s (${KB:0:16})" || fail "cu_kernel_region_sha" "sha ${KB:0:16} != $KERNEL_SHA_419"
[[ -f "$PREV_CU" ]] || PREV_CU="$(find "$SEARCH_ROOT" -name 435_kernel_maxd16.cu 2>/dev/null | head -1)"
if [[ -n "$PREV_CU" && -f "$PREV_CU" ]]; then
  cu_code_region "$PREV_CU" > "/tmp/${REV}_prev_code.cu"
  CR_=$(diff "/tmp/${REV}_prev_code.cu" "/tmp/${REV}_cur_code.cu" | grep -c '^<' || true); CA_=$(diff "/tmp/${REV}_prev_code.cu" "/tmp/${REV}_cur_code.cu" | grep -c '^>' || true)
  [[ "$CR_" == "1" && "$CA_" == "1" ]] && pass "cu_code_region_vs_435 (removed=1 added=1 code line, comments aside: the default of QMRV_ORDER; $PREV_CU)" || fail "cu_code_region_vs_435" "removed=$CR_ added=$CA_, expected 1/1"
else info "cu_code_region_vs_435" "skipped (435 .cu not found)"; fi
grep -qE '^#define QMRV_FORCED 0\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_K 8\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_CKPT 0\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_POPLOOP 2\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_COVER 1\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_ORDER 1\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_ORDER_C 8\b' "/tmp/${REV}_cur_code.cu" && pass "cu_qmrv_defaults (K 8, FORCED 0, CKPT 0, POPLOOP 2, COVER 1 as 431; ORDER 1, ORDER_C 8)" || fail "cu_qmrv_defaults" "the defaults are not 431's with QMRV_ORDER 1 / C 8"
grep -q "rev${REV} " "$CU_SRC" && pass "cu_header_note_present" || fail "cu_header_note_present" "no rev${REV} note"
"$GCC" -O2 -fopenmp -x c -o "$CPU_BIN" "$CU_SRC" -lm > "/tmp/${REV}_gcc.log" 2>&1; [[ -x "$CPU_BIN" ]] && pass "cpu_build[$CPU_BIN]" || fail "cpu_build" "$(grep -i error "/tmp/${REV}_gcc.log" | head -3)"
SLB="${SLB:-$(locate '419_n25_sliceB_307200.bin')}"; SLC="${SLC:-$(locate '419_n25_sliceC_1024.bin')}"
IN24="${IN24:-$(locate 'constellations_N24_7.bin.soa_ref_361.bin.*sched394f.bin')}"; IN25="${IN25:-$(locate 'constellations_N25_7.bin.soa_ref_361.bin.*sched394f.bin')}"
for pair in "sliceB:$SLB" "sliceC:$SLC" "N24_sched:$IN24" "N25_sched:$IN25"; do nm="${pair%%:*}"; p="${pair#*:}"
  [[ -n "$p" && -s "$p" ]] && info "located[$nm]" "$p ($(nrec "$p") records)" || info "located[$nm]" "not found (its check / cell is skipped)"; done
FREE_GB="$(df -BG . | awk 'NR==2{gsub("G","",$4); print $4}')"; [[ "${FREE_GB:-0}" -ge 5 ]] && pass "disk_free_${FREE_GB}G" || fail "disk" "only ${FREE_GB} GB free"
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
if [[ "$SKIP_BUILD" == "1" ]]; then
  [[ -x "$CU_BIN" && -x "$PY_BIN" ]] && pass "existing_binaries_used[$CU_BIN, $PY_BIN] (SKIP_BUILD=1)" || { fail "binaries_missing" "$CU_BIN / $PY_BIN absent and SKIP_BUILD=1"; summary_exit; }
else
  rm -f "$CU_BIN"; "$NVCC" -O3 -arch="$ARCH" -lineinfo -Xptxas -v -o "$CU_BIN" "$CU_SRC" -lcuda > "$LOGDIR/05_nvcc_${REV}.log" 2>&1
  [[ -x "$CU_BIN" ]] && pass "nvcc_build[$CU_BIN]" || { fail "nvcc_build" "$(grep -i error "$LOGDIR/05_nvcc_${REV}.log" | head -3)"; summary_exit; }
  L="$LOGDIR/05_nvcc_${REV}.log"
  for pair in 402:160 403:160 423:176 424:184 425:192; do IFS=: read -r LY want <<< "$pair"; ptx_stats "kernel_dfs_iter_gpu_maxd16ILi${LY}E" "$L"
    [[ "$FR" == "$want" && "$SP" == "0 bytes spill stores, 0 bytes spill loads" && "${RG:-99}" -le 44 ]] && pass "S1_ptxas_L${LY}_frame${want}_spill0_regs${RG}" || fail "S1_ptxas_L${LY}" "frame=${FR}B regs=${RG} ${SP} (expected $want / 0 / <= 44)"; done
  ptx_stats "kernel_queue_gpu" "$L"
  [[ "$FR" == "192" && "$SP" == "0 bytes spill stores, 0 bytes spill loads" ]] && pass "S1_ptxas_queue_frame192_spill0_regs${RG}" || fail "S1_ptxas_queue" "frame=${FR:-?}B regs=${RG:-?} ${SP:-no ptxas line}"
  ptx_stats "kernel_qmrv_gpu" "$L"
  [[ "$FR" == "112" && "$SP" == "0 bytes spill stores, 0 bytes spill loads" ]] && pass "S1_ptxas_qmrv_frame112_spill0_regs${RG} (435 c8: 112 / 48)" || { fail "S1_ptxas_qmrv" "frame=${FR:-?}B regs=${RG:-?} ${SP:-no ptxas line}"; summary_exit; }
fi
"$CUOBJDUMP" -sass "./$CU_BIN" > "$LOGDIR/sass/${CU_BIN}.txt" 2>&1
if [[ "$SASS_CHECK" == "1" ]]; then
for trip in "kernel_dfs_iter_gpu_maxd16ILi402E:821302f227dcd160:446:S2_402" "kernel_dfs_iter_gpu_maxd16ILi403E:e940cb96e5e65fc4:445:S3_403" "kernel_dfs_iter_gpu_maxd16ILi423E:c8316e183df391d7:447:S4_423" "kernel_dfs_iter_gpu_maxd16ILi424E:f60ecee7eab9450b:447:S5_424" "kernel_dfs_iter_gpu_maxd16ILi425E:4e3b9e8f0366db1a:454:S6_425" "kernel_queue_gpu:66d7b91957692186:355:S8_queue"; do IFS=: read -r fn want wreal tag <<< "$trip"
  read -r N_SHA N_REAL N_LOOP N_TOT <<< "$(sass_stat "$LOGDIR/sass/${CU_BIN}.txt" "$fn" LDL.64)"
  [[ "$N_SHA" == "$want" && "$N_REAL" == "$wreal" ]] && pass "${tag}_sass_is_426s (sha $N_SHA, real $N_REAL)" || { fail "${tag}_sass_differs_from_426" "sha $N_SHA real $N_REAL, recorded $want / $wreal: stop"; summary_exit; }
done
read -r N_SHA N_REAL N_LOOP N_TOT <<< "$(sass_stat "$LOGDIR/sass/${CU_BIN}.txt" "kernel_qmrv_gpu" LDL)"
[[ "$N_SHA" == "$QMRV_SHA_427" && "$N_REAL" == "$QMRV_REAL_427" ]] && pass "S9_qmrv_sass_is_435s_c8 (sha $N_SHA, real $N_REAL: the kernel 435 measured)" || { fail "S9_qmrv_sass_differs_from_435_c8" "sha $N_SHA real $N_REAL, recorded $QMRV_SHA_427 / $QMRV_REAL_427 -- not the kernel 435 measured: stop"; summary_exit; }
if [[ "$SKIP_BUILD" != "1" || ! -x "$O0_BIN" ]]; then rm -f "$O0_BIN"; "$NVCC" -O3 -arch="$ARCH" -lineinfo -DQMRV_ORDER=0 -o "$O0_BIN" "$CU_SRC" -lcuda > "$LOGDIR/05_nvcc_${REV}_order0.log" 2>&1; fi
if [[ -x "$O0_BIN" ]]; then "$CUOBJDUMP" -sass "./$O0_BIN" > "$LOGDIR/sass/${O0_BIN}.txt" 2>&1
  read -r N_SHA N_REAL N_LOOP N_TOT <<< "$(sass_stat "$LOGDIR/sass/${O0_BIN}.txt" "kernel_qmrv_gpu" LDL)"
  [[ "$N_SHA" == "$QMRV_SHA_431" && "$N_REAL" == "$QMRV_REAL_431" ]] && pass "S10_order0_build_is_431s_kernel (sha $N_SHA, real $N_REAL: -DQMRV_ORDER=0 still gives 431)" || { fail "S10_order0_build" "sha $N_SHA real $N_REAL, recorded $QMRV_SHA_431 / $QMRV_REAL_431"; summary_exit; }
else fail "S10_order0_build" "$(grep -i error "$LOGDIR/05_nvcc_${REV}_order0.log" | head -2)"; summary_exit; fi
for trip in "kernel_refill_gpu:1fa851e7544fbab9:S7_refill" "kernel_mrv_gpu:500eb8a37ec40f49:S7_mrv"; do IFS=: read -r fn want tag <<< "$trip"
  read -r N_SHA N_REAL N_LOOP N_TOT <<< "$(sass_stat "$LOGDIR/sass/${CU_BIN}.txt" "$fn" LDL)"; [[ "$N_SHA" == "$want" ]] && pass "${tag}_sass_is_426s (sha $N_SHA)" || info "${tag}_sass" "sha $N_SHA, recorded $want (not on the -g path)"; done
fi
if [[ "$SKIP_BUILD" != "1" ]]; then rm -f "$PY_BIN"; "$CODON" build -release "$PY_SRC" > "$LOGDIR/06_codon_${REV}.log" 2>&1
  [[ -x "$PY_BIN" ]] && pass "CB_codon_build[$PY_BIN]" || { fail "CB_codon_build" "$(tail -3 "$LOGDIR/06_codon_${REV}.log")"; summary_exit; }; fi

# ---------------------------------------------------------------------
# 3. CPU gates: rowscan, per-record equality of this default build
# ---------------------------------------------------------------------
banner "CPU gates"
rowscan() { # tag N input
  local out; out="$(NQ_LOGIC=rowscan "./$CPU_BIN" "$2" "$3" /dev/null 2> "$LOGDIR/cpu/rowscan_$1.err" | grep '^\[rowscan-done\]')"
  echo "$out" > "$LOGDIR/cpu/rowscan_$1.txt"
  if [[ "$out" == *"verdict=OK"* ]]; then pass "RS_$1 ($(echo "$out" | grep -o 'records=[0-9]*\|min_rows=[0-9]*\|max_rows=[0-9]*\|max_pos=[0-9]*\|cover_exceeds_rows=[0-9]*' | tr '\n' ' '))"
  else fail "RS_$1" "${out:-no rowscan line (see $LOGDIR/cpu/rowscan_$1.err)} -- the mrv counting rule does not hold on this input: qmrv must not run on it"; return 1; fi
}
RS_OK=1
for n in $(seq "$NMIN" "$NMAX"); do rowscan "N$n" "$n" "${INP[$n]}" || RS_OK=0; done
[[ "$NMAX" -lt 24 && -n "$IN24" && -s "$IN24" ]] && { rowscan "N24" 24 "$IN24" || RS_OK=0; }
[[ "$NMAX" -lt 25 && -n "$IN25" && -s "$IN25" ]] && { rowscan "N25" 25 "$IN25" || RS_OK=0; }
[[ "$RS_OK" == "1" ]] || summary_exit
if [[ -n "$SLC" && -s "$SLC" ]]; then
  nc=64; [[ "$(nrec "$SLC")" -lt "$nc" ]] && nc="$(nrec "$SLC")"
  NQ_LOGIC=queue "./$CPU_BIN" "$NSL" "$SLC" "$LOGDIR/cpu/ref_C.bin" "$nc" > "$LOGDIR/cpu/ref_C.log" 2>&1; NQ_LOGIC=qmrv "./$CPU_BIN" "$NSL" "$SLC" "$LOGDIR/cpu/qmrv_C.bin" "$nc" > "$LOGDIR/cpu/qmrv_C.log" 2>&1
  if grep -q '^\[kernel-cputest-done\]' "$LOGDIR/cpu/qmrv_C.log" && [[ "$(stat -c %s "$LOGDIR/cpu/qmrv_C.bin" 2>/dev/null)" == "$(( nc * 8 ))" ]] && cmp -s "$LOGDIR/cpu/ref_C.bin" "$LOGDIR/cpu/qmrv_C.bin"; then pass "Y2_cpu_qmrv_equals_queue_sliceC ($nc records, per record; $(grep -o 'qmrv_forced=[0-9]' "$LOGDIR/cpu/qmrv_C.log" | head -1))"
  else fail "Y2_cpu_qmrv_sliceC" "the default build differs from the queue search on the CPU"; summary_exit; fi
fi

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
# ---------------------------------------------------------------------
# 4. G: the production path
# ---------------------------------------------------------------------
apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr -d ' ')"
[[ -z "$apps" ]] && pass "gpu_empty_before" || { fail "gpu_empty_before" "compute process(es) present: $apps"; summary_exit; }
banner "G: ./$PY_BIN -g $NMIN $NMAX  (timeout $TIMEOUT_DURATION)"
dlog="$CRLOG/dispatch.log"; before=0; [[ -f "$dlog" ]] && before="$(wc -l < "$dlog")"
for n in $(seq "$NMIN" "$NMAX"); do rm -f "$CRLOG/crunner_${CU_BIN}_N${n}.log" "/tmp/crunner_N${n}_results.bin"; done
echo "time,sm_mhz,mem_mhz,power_w,temp_c,util_pct" > "$LOGDIR/clk_G.tsv"
( while true; do nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader,nounits 2>/dev/null; sleep "$CLK_INTERVAL"; done ) >> "$LOGDIR/clk_G.tsv" 2>/dev/null & CLKPID=$!
START="$(date -Is)"; info "G_start" "$START"
if command -v script >/dev/null 2>&1; then
  env -u NQ_PAD_MB -u NQ_CARVEOUT -u NQ_EXTRA_CTX -u NQ_LAYOUT -u NQ_LOGIC -u NQ_REC_OUT -u NQ_HELPER_CTX -u NQ_HELPER_MB -u NQ_MAX_BLOCKS -u NQ_BLOCK \
    script -qfec "timeout --signal=TERM --kill-after=60s $TIMEOUT_DURATION ./$PY_BIN -g $NMIN $NMAX" "$LOGDIR/3_G.stdout"; rc=$?
else
  env -u NQ_PAD_MB -u NQ_CARVEOUT -u NQ_EXTRA_CTX -u NQ_LAYOUT -u NQ_LOGIC -u NQ_REC_OUT -u NQ_HELPER_CTX -u NQ_HELPER_MB -u NQ_MAX_BLOCKS -u NQ_BLOCK \
    timeout --signal=TERM --kill-after=60s "$TIMEOUT_DURATION" "./$PY_BIN" -g "$NMIN" "$NMAX" 2>&1 | tee "$LOGDIR/3_G.stdout"; rc=${PIPESTATUS[0]}
fi
kill "$CLKPID" 2>/dev/null; wait "$CLKPID" 2>/dev/null || true
info "G_end" "$(date -Is) rc=$rc"
[[ -f "$dlog" ]] && tail -n +"$((before+1))" "$dlog" > "$LOGDIR/3_G_dispatch.log"
apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr -d ' ')"; [[ -z "$apps" ]] && pass "gpu_residue_none" || fail "gpu_residue" "$apps"
[[ "$rc" == "0" ]] && pass "G_rc0" || fail "G_rc" "rc=$rc ($( [[ "$rc" == "124" ]] && echo timeout || tail -2 "$LOGDIR/3_G.stdout" | tr -d '\r' | tr '\n' ' '))"
printf 'cell\tN\tlogic\tmax_blocks\trecords\tkernel_ms\ttotal_sum\tprevious_ms\tratio_vs_previous\tresults_sha\tstart\n' > "$TSV"
declare -A GMS
for n in $(seq "$NMIN" "$NMAX"); do
  src="$CRLOG/crunner_${CU_BIN}_N${n}.log"; LG="$LOGDIR/3_G${n}.log"
  if [[ ! -f "$src" ]]; then fail "G${n}_log" "no crunner log at $src (the -g run did not reach N=$n)"; continue; fi
  cp "$src" "$LG"; cp -f "/tmp/crunner_N${n}_results.bin" "$LOGDIR/bins/G${n}_results.bin" 2>/dev/null || true
  KMS="$(grep -o 'kernel_ms=[0-9.]*' "$LG" | head -1 | cut -d= -f2)"; TOT="$(grep -o 'total_sum=[0-9]*' "$LG" | head -1 | cut -d= -f2)"; REC="$(grep -o 'records=[0-9]*' "$LG" | head -1 | cut -d= -f2)"
  LOGV="$(grep -o '\[gpu-logic\] N=[0-9]* requested=[a-z0-9]* logic=[a-z]*' "$LG" | head -1 | grep -o 'logic=[a-z]*' | cut -d= -f2)"
  SHA="$(sha256sum "$LOGDIR/bins/G${n}_results.bin" 2>/dev/null | cut -c1-16)"; GMS[$n]="${KMS:-}"
  R="$(ratio "${KMS:-0}" "${PROD[$n]}")"
  printf 'G%s\t%s\t%s\t'"${BK}x$MB"'\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$n" "$n" "${LOGV:-?}" "${REC:-?}" "${KMS:-?}" "${TOT:-?}" "${PROD[$n]}" "$R" "${SHA:-?}" "$START" >> "$TSV"
  [[ "${LOGV:-}" == "qmrv" ]] && pass "G${n}_logic_is_qmrv" || fail "G${n}_logic" "logic=${LOGV:-?} -- the -g path did not select the qmrv search"
  grep -q 'qmrv_k=8 qmrv_forced=0 qmrv_ckpt=0 qmrv_poploop=2 qmrv_cover=1' "$LG" && grep -q 'qmrv_order=1 qmrv_order_c=8' "$LG" && pass "G${n}_variant_is_p2_order1_c8" || fail "G${n}_variant" "$(grep -o 'qmrv_k=.*' "$LG" | head -1)"
  grep "N=${n} .*NQ_LOGIC=qmrv" "$LOGDIR/3_G_dispatch.log" 2>/dev/null | grep "NQ_BLOCK=${BK} " | grep -q "NQ_MAX_BLOCKS=${MB} " && pass "G${n}_dispatch_names_NQ_BLOCK_${BK}_NQ_MAX_BLOCKS_${MB}_NQ_LOGIC_qmrv" || fail "G${n}_dispatch" "$(grep "N=${n} " "$LOGDIR/3_G_dispatch.log" 2>/dev/null | head -1 | cut -c1-200)"
  grep -q "\[gpu-config\] BLOCK=${BK} MAX_BLOCKS=${MB} " "$LG" && grep -q 'helpers=1' "$LG" && pass "G${n}_config_${BK}x${MB}_helper1" || fail "G${n}_config" "$(grep -o '\[gpu-config\].*' "$LG" | head -1)"
  grep -q "claims=$(( ${REC:-0} + THREADS )) " "$LG" && pass "G${n}_queue_drained (claims = records + $THREADS)" || fail "G${n}_claims" "$(grep -o '\[gpu-queue\] claims.*' "$LG" | head -1)"
  if grep -q '\[gpu-run-correctness\] MATCH' "$LG" && [[ "$TOT" == "${ORACLE[$n]}" ]]; then pass "G${n}_oracle_MATCH total_sum=$TOT"; else fail "G${n}_oracle" "total_sum=${TOT:-?} expected ${ORACLE[$n]}"; fi
  if [[ -n "${BINSHA[$n]:-}" ]]; then [[ "$SHA" == "${BINSHA[$n]}" ]] && pass "G${n}_per_thread_results_sha_${SHA:0:8} (the same 71,680 sums as 431)" || fail "G${n}_per_thread_results" "sha ${SHA:-?} != ${BINSHA[$n]}"; else info "G${n}_results_sha" "${SHA:-?} (no earlier per-thread reference at N=$n: this becomes it)"; fi
  info "G${n}_PRODUCTION_VALUE" "N=$n kernel_ms=$KMS ($(hms "$KMS")) = $R x the previous production value ${PROD[$n]} ms"
  if band "$R" 0 0.9999; then pass "G${n}_faster_than_431 ($R x ${PROD[$n]} ms)"; else fail "G${n}_not_faster_than_431" "$R x 431's value"; fi
  if [[ -n "${C8MS[$n]:-}" ]]; then rc8="$(ratio "${KMS:-0}" "${C8MS[$n]}")"; if band "$rc8" 0.97 1.03; then pass "P${n}_within_3pct_of_435_c8 ($rc8 x ${C8MS[$n]} ms)"; else info "P${n}_outside_statement" "G$n / 435's c8 cell = $rc8, stated 0.97 .. 1.03"; fi
  elif [[ "$n" == "23" ]]; then if band "$R" 0.88 0.94; then pass "P23_G23_over_431_in_0.88_0.94 ($R; trip ratio on the real sample 0.9106)"; else info "P23_outside_statement" "G23 / 431's G23 = $R, stated 0.88 .. 0.94"; fi; fi
done
read -r pw lo mhz secs <<< "$(power_of "$LOGDIR/clk_G.tsv")"; info "power[G]" "$secs s under load: mean $pw W, $lo s below 200 W, SM clock mean $mhz MHz"
echo "----- the -g table -----"; tr -d '\r' < "$LOGDIR/3_G.stdout" | grep -vE '^Script (started|done)'
G_HARD="$HARDFAIL"

# ---------------------------------------------------------------------
# 4b. D25: does -g reach the runner at N=25? (started, checked, stopped -- not a measurement)
# ---------------------------------------------------------------------
IN25_HERE="constellations_N25_7.bin.soa_ref_361.bin.d17only_417.bin.sched394f.bin"
if [[ "$D25" != "1" ]]; then info "D25" "skipped (D25=0)"
elif [[ "$G_HARD" -ne 0 ]]; then info "D25" "skipped (the G run has HARD failures)"
elif [[ ! -s "$IN25_HERE" ]]; then info "D25" "skipped: $IN25_HERE is not in this directory (-g 25 would have nothing to take)"
else
  banner "D25: ./$PY_BIN -g 25 25 is started, checked and stopped"
  d_before=0; [[ -f "$dlog" ]] && d_before="$(wc -l < "$dlog")"
  D25LOG="$CRLOG/crunner_${CU_BIN}_N25.log"; rm -f "$D25LOG"
  env -u NQ_PAD_MB -u NQ_CARVEOUT -u NQ_EXTRA_CTX -u NQ_LAYOUT -u NQ_LOGIC -u NQ_REC_OUT -u NQ_HELPER_CTX -u NQ_HELPER_MB -u NQ_MAX_BLOCKS -u NQ_BLOCK \
    setsid timeout --signal=TERM --kill-after=20s 1200s "./$PY_BIN" -g 25 25 > "$LOGDIR/6_D25.stdout" 2>&1 &
  D25PID=$!; d_seen=0; d_run=0
  for _ in $(seq 1 180); do      # up to 15 min: the stream and its marker may have to be made first
    sleep 5
    if [[ -f "$dlog" ]] && tail -n +"$((d_before+1))" "$dlog" | grep "\[crunner-dispatch\] N=25 " | grep -qF "$IN25_HERE"; then d_seen=1; fi
    if [[ -f "$D25LOG" ]] && grep -q "\[gpu-config\] BLOCK=${BK} MAX_BLOCKS=${MB} " "$D25LOG"; then d_run=1; break; fi
    if tail -n +"$((d_before+1))" "$dlog" 2>/dev/null | grep -q "\[crunner-input-missing\] N=25"; then break; fi
    kill -0 "$D25PID" 2>/dev/null || break
  done
  [[ -f "$dlog" ]] && tail -n +"$((d_before+1))" "$dlog" > "$LOGDIR/6_D25_dispatch.log"
  [[ -f "$D25LOG" ]] && cp "$D25LOG" "$LOGDIR/6_D25_runner.log"
  # stop it: the whole session of the started command, then anything of ours still on the GPU
  kill -TERM -- "-$D25PID" 2>/dev/null; sleep 3; pkill -TERM -f "^\./${CU_BIN} 25 " 2>/dev/null; sleep 5
  kill -KILL -- "-$D25PID" 2>/dev/null; pkill -KILL -f "^\./${CU_BIN} 25 " 2>/dev/null; wait "$D25PID" 2>/dev/null || true
  for _ in $(seq 1 24); do apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr -d ' ')"; [[ -z "$apps" ]] && break; sleep 5; done
  rm -f "$D25LOG" /tmp/crunner_N25_results.bin
  [[ "$d_seen" == "1" ]] && pass "D25_dispatch_names_the_schedule_ordered_input ($IN25_HERE)" || fail "D25_dispatch" "$(tail -2 "$LOGDIR/6_D25_dispatch.log" 2>/dev/null | cut -c1-240) | $(tail -2 "$LOGDIR/6_D25.stdout" | tr -d '\r' | tr '\n' ' ' | cut -c1-160)"
  [[ "$d_run" == "1" ]] && pass "D25_runner_started_at_${BK}x${MB} ($(grep -o 'records=[0-9]*' "$LOGDIR/6_D25_runner.log" | head -1), then stopped)" || fail "D25_runner_not_started" "no [gpu-config] line from the N=25 runner within 15 min"
  [[ -z "$apps" ]] && pass "D25_gpu_empty_after_stop" || fail "D25_gpu_residue" "$apps -- stop these before anything else is run"
  G_HARD="$HARDFAIL"
fi
if [[ "$HARDFAIL" -eq 0 ]]; then info "ADOPTION" "436 is the production .py / binary: qmrv p2 at $BK x $MB with the row slots centre first (QMRV_ORDER 1, C 8). The kernel_ms above are the production values of N=$NMIN .. N=$NMAX"; else info "ADOPTION" "NOT adopted -- see FAIL lines (434Py / 434 binary remain production)"; fi

# ---------------------------------------------------------------------
# 5. SIDE: the neighbours of the adopted pair at N=21 (does not enter the adoption)
# ---------------------------------------------------------------------
run_cell() { # TAG BIN N INPUT EXPECT BLOCK MB TIMEOUT  (direct run, NQ_LOGIC=qmrv)
  local tag="$1" bin="$2" n="$3" in="$4" exp="$5" bk="$6" mb="$7" to="$8" lg="$LOGDIR/cell_$1.log" out="$LOGDIR/bins/$1_results.bin"
  C_MS=""
  local apps; apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr -d ' ')"
  if [[ -n "$apps" ]]; then fail "${tag}_gpu_empty_before" "compute process(es) present: $apps"; return 1; fi
  echo "time,sm_mhz,mem_mhz,power_w,temp_c,util_pct" > "$LOGDIR/clk_${tag}.tsv"
  ( while true; do nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader,nounits 2>/dev/null; sleep "$CLK_INTERVAL"; done ) >> "$LOGDIR/clk_${tag}.tsv" 2>/dev/null &
  local clkpid=$! start; start="$(date -Is)"
  env -u NQ_PAD_MB -u NQ_CARVEOUT -u NQ_EXTRA_CTX -u NQ_LAYOUT -u NQ_REC_OUT NQ_BLOCK="$bk" NQ_MAX_BLOCKS="$mb" NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 \
    timeout --signal=TERM --kill-after=60s "$to" "./$bin" "$n" "$in" "$out" "$exp" > "$lg" 2>&1; local rc=$?
  kill "$clkpid" 2>/dev/null; wait "$clkpid" 2>/dev/null || true
  local kms tot recs pw lo mhz secs
  kms="$(grep -o 'kernel_ms=[0-9.]*' "$lg" | head -1 | cut -d= -f2)"; tot="$(grep -o 'total_sum=[0-9]*' "$lg" | head -1 | cut -d= -f2)"; recs="$(grep -o 'records=[0-9]*' "$lg" | head -1 | cut -d= -f2)"
  read -r pw lo mhz secs <<< "$(power_of "$LOGDIR/clk_${tag}.tsv")"
  printf '%s\t%s\tqmrv\t%s\t%s\t%s\t%s\t-\t-\t%s\t%s\n' "$tag" "$n" "${bk}x${mb}" "${recs:-?}" "${kms:-?}" "${tot:-?}" "$(sha256sum "$out" 2>/dev/null | cut -c1-16)" "$start" >> "$TSV"
  rm -f "$out"
  if [[ "$rc" == "0" && -n "$kms" && "$tot" == "$exp" ]] && grep -q '\[gpu-run-correctness\] MATCH' "$lg" && grep -q "\[gpu-config\] BLOCK=${bk} MAX_BLOCKS=${mb} " "$lg" && grep -q "claims=$(( ${recs:-0} + bk * mb )) " "$lg"; then
    pass "${tag} [$(grep -o 'qmrv_poploop=[0-9]' "$lg" | head -1), N=$n, ${bk}x${mb}] kernel_ms=$kms ($(hms "$kms")) total_sum=$tot MATCH | ${pw} W mean, ${lo} s below 200 W, SM ${mhz} MHz"; C_MS="$kms"
  else fail "${tag}" "rc=$rc total_sum=${tot:-?} expected $exp ($(tail -1 "$lg" | cut -c1-160))"; return 1; fi
}
if [[ "$SIDE" == "1" && "$G_HARD" -eq 0 && "$NMIN" -le 21 && -n "${GMS[21]:-}" ]]; then
  banner "SIDE: the neighbours of p2 at ${BK}x${MB}, N=21, direct runs (not part of the adoption)"
  side() { # TAG BIN BLOCK MB
    run_cell "$1" "$2" 21 "${INP[21]}" "${ORACLE[21]}" "$3" "$4" 20m && { rs="$(ratio "$C_MS" "${GMS[21]}")"
      if band "$rs" 0.97 1.05; then pass "P_$1_in_0.97_1.05_of_G21 ($rs)"; elif band "$rs" 0 0.9699; then info "P_$1_FASTER_than_the_adopted_pair" "$1 / G21 = $rs (< 0.97): worth its own revision"; else info "P_$1_outside_statement" "$1 / G21 = $rs, stated 0.97 .. 1.05"; fi; }
  }
  side S_p2_64x960 "$CU_BIN" 64 960
  side S_p2_64x1280 "$CU_BIN" 64 1280
  if [[ "$SKIP_BUILD" != "1" || ! -x "$P3_BIN" ]]; then rm -f "$P3_BIN"; "$NVCC" -O3 -arch="$ARCH" -lineinfo -DQMRV_POPLOOP=3 -o "$P3_BIN" "$CU_SRC" -lcuda > "$LOGDIR/05_nvcc_${REV}_p3.log" 2>&1; fi
  if [[ -x "$P3_BIN" ]]; then side S_p3_64x1120 "$P3_BIN" "$BK" "$MB"; else info "S_p3_64x1120" "skipped (the p3 build failed: $(grep -i error "$LOGDIR/05_nvcc_${REV}_p3.log" 2>/dev/null | head -1))"; fi
fi
banner "Results"; python3 - "$TSV" <<'PYEOF' | tee "$LOGDIR/9_cells.txt"
import sys
rows=[l.rstrip('\n').split('\t') for l in open(sys.argv[1])]
w=[max(len(r[i]) for r in rows if i<len(r)) for i in range(len(rows[0]))]
for r in rows: print('  '.join(c.ljust(w[i]) for i,c in enumerate(r)))
PYEOF
echo "results: $TSV"
summary_exit
