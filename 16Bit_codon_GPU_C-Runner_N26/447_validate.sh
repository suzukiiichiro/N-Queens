#!/usr/bin/env bash
# 447_validate.sh -- PRODUCTION SWITCH: QMRV_POSB defaults to 1; the .py's -g path runs ./447_kernel_maxd16.
#   The form of 431 / 434 / 436 / 441: -g 21 23 through the .py.
#
# WHY: 446 (OK=66, FAIL=0): QMRV_POSB (the row table holds a row's pos only; its candidates come from the two diagonal masks)
#   is 0.9041 x at N=21 and 0.9064 x at N=22, every cell oracle MATCH and the same results.bin as production; the same trips.
#   The adoption rule is met; this revision makes it the default and measures N=21 .. 23. QMRV_SLK stays 0 (1.0086 x: closed).
#
#   S0 static: the .py's 447 note, tags, table entry, 3/3 vs 446Py (when found); .cu kernel region sha == 419's, the code
#      region's fingerprint vs 446's .cu (when found), the qmrv defaults are 441's, QMRV_POSB defaults to 1 and its default
#      stands above the #if that picks the row macro, QMRV_SLK and the other trial switches default to 0                    HARD
#   S1 ptxas / S2-S8 SASS of the 426 kernels / S9 default kernel_qmrv_gpu == 446's posb (7738e911, 806, 112 B)              HARD
#   S10 -DQMRV_POSB=0: kernel_qmrv_gpu == 441's (2621c6f0, 798)                                                             HARD
#   Y2  CPU: the default build == the -DQMRV_POSB=0 build, record by record, on the first Y2_RECORDS records of N=21        HARD
#   RS  CPU: NQ_LOGIC=rowscan of the default build (QMRV_POSB on) over the WHOLE input of every N that runs: the row table
#       is what the two diagonal masks give for every record (table_ne_masks=0 verdict=OK) -- what QMRV_POSB rests on       HARD
#   G   ./447Py_kernel_maxd16_final -g 21 NMAX (default 23). Per N: qmrv with QMRV_POSB, 64 x 1120, claims, oracle MATCH,
#       results.bin sha == production's, <= ADOPT (0.97) x 441                                                              HARD
#   P   G21 within 3 % of 446's B21, G22 within 3 % of 446's N22, G23 / 441 in 0.89 .. 0.93
#
# USAGE: bash 447_validate.sh 2>&1 | tee 447_validate_stdout.log   (inside screen). About 50 min (N=23: about 39).
#   STATIC_ONLY=1; SKIP_BUILD=1; NMAX=22 (about 8 min); Y2=0; Y2_RECORDS=1000; ADOPT=0.97.

set -u
REV="447"
SKIP_BUILD="${SKIP_BUILD:-0}"; STATIC_ONLY="${STATIC_ONLY:-0}"
SEARCH_ROOT="${SEARCH_ROOT:-$HOME}"
PY_SRC="${PY_SRC:-447Py_kernel_maxd16_final.py}"; PY_BIN="${PY_BIN:-${PY_SRC%.py}}"
PREV_PY="${PREV_PY:-446Py_kernel_maxd16_final.py}"; PREV_CU="${PREV_CU:-446_kernel_maxd16.cu}"
CU_SRC="${CU_SRC:-447_kernel_maxd16.cu}"; CU_BIN="${CU_BIN:-447_kernel_maxd16}"
BK="${BK:-64}"; MB="${MB:-1120}"
NMIN="${NMIN:-21}"; NMAX="${NMAX:-23}"; Y2="${Y2:-1}"; Y2_RECORDS="${Y2_RECORDS:-1000}"; ADOPT="${ADOPT:-0.97}"
CU_DIFF_REMOVED="${CU_DIFF_REMOVED:-4}"; CU_DIFF_ADDED="${CU_DIFF_ADDED:-4}"
ZERO_FLAGS="-DQMRV_POSB=0"
QMRV_SHA_436="${QMRV_SHA_441:-2621c6f06d703018}"; QMRV_REAL_436="${QMRV_REAL_441:-798}"   # -DQMRV_POSB=0 = 441's kernel
KERNEL_SHA_419="3b67e26c23bf3454"; QMRV_SHA_427="${QMRV_SHA_POSB:-7738e911e7606793}"; QMRV_REAL_427="${QMRV_REAL_POSB:-806}"   # 446's posb binary
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"; CUOBJDUMP="${CUOBJDUMP:-/usr/local/cuda/bin/cuobjdump}"; CODON="${CODON:-codon}"; ARCH="${ARCH:-sm_86}"
CLK_INTERVAL="${CLK_INTERVAL:-5}"; SASS_CHECK="${SASS_CHECK:-1}"
declare -A ORACLE=([21]="${ORACLE21:-314666222712}" [22]="${ORACLE22:-2691008701644}" [23]="${ORACLE23:-24233937684440}")
declare -A PROD=([21]=34062.910 [22]=292162.938 [23]=2568175.000)          # 441 (production: qmrv p2, centre-first slots, idem / noundo / twocf, 64 x 1120)
declare -A BINSHA=([21]="${BINSHA21:-aaee8e89}" [22]="${BINSHA22:-756cffdf}" [23]="${BINSHA23:-b56eeda5}")   # stride 71,680 (431), first 8 hex
declare -A T440=([21]=30757.973 [22]=264815.031)                           # 446: B21, N22 (QMRV_POSB)
# the production inputs, by name (the files -g reads)
declare -A INGLOB=([21]="constellations_N21_6.bin.soa_ref_361.bin.*sched394f.bin" [22]="constellations_N22_7.bin.soa_ref_361.bin.maxd14only_363.bin.sched394f.bin" [23]="constellations_N23_7.bin.soa_ref_361.bin.maxd16only_413.bin.sched394f.bin" [24]="constellations_N24_7.bin.soa_ref_361.bin.d16only_415.bin.sched394f.bin" [25]="constellations_N25_7.bin.soa_ref_361.bin.d17only_417.bin.sched394f.bin")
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
    rm -f "$LOGDIR"/bins/*_results.bin 2>/dev/null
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
[[ -f "$PREV_PY" ]] || PREV_PY="$(find "$SEARCH_ROOT" -name 446Py_kernel_maxd16_final.py 2>/dev/null | head -1)"
if [[ -n "$PREV_PY" && -f "$PREV_PY" ]]; then
  py_code_region "$PREV_PY" > "/tmp/${REV}_prev_code.py"
  PR_=$(diff "/tmp/${REV}_prev_code.py" "$CODE" | grep -c '^<' || true); PA_=$(diff "/tmp/${REV}_prev_code.py" "$CODE" | grep -c '^>' || true)
  [[ "$PR_" == "3" && "$PA_" == "3" ]] && pass "py_diff_fingerprint_vs_446Py (removed=3 added=3 EXECUTABLE lines: the two tags and the binary name; $PREV_PY)" || fail "py_diff_fingerprint_vs_446Py" "removed=$PR_ added=$PA_, expected 3/3"
else info "py_diff_fingerprint_vs_446Py" "skipped (446Py not found)"; fi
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
[[ -f "$PREV_CU" ]] || PREV_CU="$(find "$SEARCH_ROOT" -name 446_kernel_maxd16.cu 2>/dev/null | head -1)"
if [[ -n "$PREV_CU" && -f "$PREV_CU" ]]; then
  cu_code_region "$PREV_CU" > "/tmp/${REV}_prev_code.cu"
  CR_=$(diff "/tmp/${REV}_prev_code.cu" "/tmp/${REV}_cur_code.cu" | grep -c '^<' || true); CA_=$(diff "/tmp/${REV}_prev_code.cu" "/tmp/${REV}_cur_code.cu" | grep -c '^>' || true)
  [[ "$CR_" == "$CU_DIFF_REMOVED" && "$CA_" == "$CU_DIFF_ADDED" ]] && pass "cu_diff_fingerprint_vs_446 (removed=$CR_ added=$CA_ code lines, comments aside; $PREV_CU)" || fail "cu_diff_fingerprint_vs_446" "removed=$CR_ added=$CA_, expected $CU_DIFF_REMOVED/$CU_DIFF_ADDED"
else info "cu_diff_fingerprint_vs_446" "skipped (446 .cu not found)"; fi
grep -qE '^#define QMRV_IDEM 1\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_NOUNDO 1\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_TWOCF 1\b' "/tmp/${REV}_cur_code.cu" && pass "cu_440_switches_default_to_1 (QMRV_IDEM, QMRV_NOUNDO, QMRV_TWOCF)" || fail "cu_440_switches_default_to_1" "a 440 switch is not 1 by default"
grep -qE '^#define QMRV_POSB 1\b' "/tmp/${REV}_cur_code.cu" && ! grep -qE '^#define QMRV_POSB 0\b' "/tmp/${REV}_cur_code.cu" && pass "cu_posb_defaults_to_1 (and no second default)" || fail "cu_posb_defaults_to_1" "'#define QMRV_POSB 1' must be the only default"
# the default must stand above the #if that picks the row macro (a default below it is not seen there)
awk '/^#define QMRV_POSB 1/{d=NR} /^#(if|elif) .*QMRV_POSB/{ if (!u) u=NR } END{exit !(d>0 && u>0 && d<u)}' "/tmp/${REV}_cur_code.cu" && pass "cu_posb_default_stands_above_its_first_use" || fail "cu_posb_default_stands_above_its_first_use" "'#define QMRV_POSB 1' must come before the first '#if ... QMRV_POSB'"
grep -qE '^#define QMRV_SLK 0\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_RUNPOP 0\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_FLAT 0\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_LOW 0\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_MULPOS 0\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_MULT 0\b' "/tmp/${REV}_cur_code.cu" && pass "cu_trial_switches_default_to_0 (SLK, RUNPOP, FLAT, LOW, MULPOS, MULT)" || fail "cu_trial_switches_default_to_0" "SLK / RUNPOP / FLAT / LOW / MULPOS / MULT must be 0 by default"
# the defaults must stand above the #if that picks the row macro (a default below it is not seen there)
awk '/^#define QMRV_IDEM 1/{d=NR} /^#if QMRV_IDEM$/{ if (!u) u=NR } END{exit !(d>0 && u>0 && d<u)}' "/tmp/${REV}_cur_code.cu" && pass "cu_idem_default_stands_above_its_first_use" || fail "cu_idem_default_stands_above_its_first_use" "'#define QMRV_IDEM 1' must come before the first '#if QMRV_IDEM'"
grep -qE '^#define QMRV_FORCED 0\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_K 8\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_CKPT 0\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_POPLOOP 2\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_COVER 1\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_ORDER 1\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_ORDER_C 8\b' "/tmp/${REV}_cur_code.cu" && pass "cu_qmrv_defaults_are_436s (K 8, FORCED 0, CKPT 0, POPLOOP 2, COVER 1, ORDER 1, ORDER_C 8)" || fail "cu_qmrv_defaults" "the defaults are not 436's"
grep -q "rev${REV} " "$CU_SRC" && pass "cu_header_note_present" || fail "cu_header_note_present" "no rev${REV} note"
mkdir -p "$LOGDIR/sass" "$LOGDIR/bins"; pass "logdir_created[$LOGDIR]"
{ echo "=== $REV env (pre) $(date -Is) ==="; nvidia-smi 2>&1; } > "$LOGDIR/00_env_pre.txt" 2>&1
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
  [[ "$FR" == "112" && "$SP" == "0 bytes spill stores, 0 bytes spill loads" ]] && pass "S1_ptxas_qmrv_frame112_spill0_regs${RG} (446 posb: 112 / 54)" || { fail "S1_ptxas_qmrv" "frame=${FR:-?}B regs=${RG:-?} ${SP:-no ptxas line}"; summary_exit; }
fi
"$CUOBJDUMP" -sass "./$CU_BIN" > "$LOGDIR/sass/${CU_BIN}.txt" 2>&1
if [[ "$SASS_CHECK" == "1" ]]; then
for trip in "kernel_dfs_iter_gpu_maxd16ILi402E:821302f227dcd160:446:S2_402" "kernel_dfs_iter_gpu_maxd16ILi403E:e940cb96e5e65fc4:445:S3_403" "kernel_dfs_iter_gpu_maxd16ILi423E:c8316e183df391d7:447:S4_423" "kernel_dfs_iter_gpu_maxd16ILi424E:f60ecee7eab9450b:447:S5_424" "kernel_dfs_iter_gpu_maxd16ILi425E:4e3b9e8f0366db1a:454:S6_425" "kernel_queue_gpu:66d7b91957692186:355:S8_queue"; do IFS=: read -r fn want wreal tag <<< "$trip"
  read -r N_SHA N_REAL N_LOOP N_TOT <<< "$(sass_stat "$LOGDIR/sass/${CU_BIN}.txt" "$fn" LDL.64)"
  [[ "$N_SHA" == "$want" && "$N_REAL" == "$wreal" ]] && pass "${tag}_sass_is_426s (sha $N_SHA, real $N_REAL)" || { fail "${tag}_sass_differs_from_426" "sha $N_SHA real $N_REAL, recorded $want / $wreal: stop"; summary_exit; }
done
read -r N_SHA N_REAL N_LOOP N_TOT <<< "$(sass_stat "$LOGDIR/sass/${CU_BIN}.txt" "kernel_qmrv_gpu" LDL)"
[[ "$N_SHA" == "$QMRV_SHA_427" && "$N_REAL" == "$QMRV_REAL_427" ]] && pass "S9_qmrv_sass_is_446s_posb (sha $N_SHA, real $N_REAL: the binary 446 measured)" || { fail "S9_qmrv_sass_differs_from_446s_posb" "sha $N_SHA real $N_REAL, recorded $QMRV_SHA_427 / $QMRV_REAL_427: stop"; summary_exit; }
for trip in "kernel_refill_gpu:1fa851e7544fbab9:S7_refill" "kernel_mrv_gpu:500eb8a37ec40f49:S7_mrv"; do IFS=: read -r fn want tag <<< "$trip"
  read -r N_SHA N_REAL N_LOOP N_TOT <<< "$(sass_stat "$LOGDIR/sass/${CU_BIN}.txt" "$fn" LDL)"; [[ "$N_SHA" == "$want" ]] && pass "${tag}_sass_is_426s (sha $N_SHA)" || info "${tag}_sass" "sha $N_SHA, recorded $want (not on the -g path)"; done
fi
if [[ "$SKIP_BUILD" != "1" && -s rev386_validation_helpers.py ]]; then rm -f "$PY_BIN"; "$CODON" build -release "$PY_SRC" > "$LOGDIR/06_codon_${REV}.log" 2>&1
  [[ -x "$PY_BIN" ]] && pass "CB_codon_build[$PY_BIN]" || { fail "CB_codon_build" "$(tail -3 "$LOGDIR/06_codon_${REV}.log")"; summary_exit; }
else info "CB_codon_build" "skipped (rev386_validation_helpers.py is not in this directory, or SKIP_BUILD=1); the .py differs from 446Py in two tags and the binary name"; fi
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
# 2b. S10: the -DQMRV_POSB=0 build is 441's kernel.  Y2: CPU, the default build == the -DQMRV_POSB=0 build.  RS: rowscan
# ---------------------------------------------------------------------
banner "S10 / Y2 / RS"
field() { grep -o "$2=[0-9.]*" "$1" 2>/dev/null | head -1 | cut -d= -f2; }
if [[ "$SKIP_BUILD" != "1" ]]; then
  ZB="${CU_BIN}_zero"; rm -f "$ZB"; "$NVCC" -O3 -arch="$ARCH" -lineinfo -Xptxas -v $ZERO_FLAGS -o "$ZB" "$CU_SRC" -lcuda > "$LOGDIR/05_nvcc_${REV}_zero.log" 2>&1
  [[ -x "$ZB" ]] || { fail "S10_nvcc_build" "$(grep -i error "$LOGDIR/05_nvcc_${REV}_zero.log" | head -3)"; summary_exit; }
  "$CUOBJDUMP" -sass "./$ZB" > "$LOGDIR/sass/${ZB}.txt" 2>&1
  read -r N_SHA N_REAL N_LOOP N_TOT <<< "$(sass_stat "$LOGDIR/sass/${ZB}.txt" "kernel_qmrv_gpu" LDL)"
  if [[ "$SASS_CHECK" != "1" ]]; then info "S10" "not checked (SASS_CHECK=$SASS_CHECK)"
  elif [[ "$N_SHA" == "$QMRV_SHA_436" && "$N_REAL" == "$QMRV_REAL_436" ]]; then pass "S10_posb0_build_is_441s_kernel (sha $N_SHA, real $N_REAL)"
  else fail "S10_posb0_build_differs_from_441" "sha $N_SHA real $N_REAL, recorded $QMRV_SHA_436 / $QMRV_REAL_436"; summary_exit; fi
  rm -f "$ZB"
else info "S10" "skipped (SKIP_BUILD=1)"; fi
if [[ "$Y2" == "1" ]]; then
  gcc -O2 -fopenmp -x c -o "$LOGDIR/bins/cpu_default" "$CU_SRC" -lm > "$LOGDIR/07_gcc.log" 2>&1 && gcc -O2 -fopenmp -x c $ZERO_FLAGS -o "$LOGDIR/bins/cpu_zero" "$CU_SRC" -lm >> "$LOGDIR/07_gcc.log" 2>&1
  if [[ -x "$LOGDIR/bins/cpu_default" && -x "$LOGDIR/bins/cpu_zero" ]]; then
    NQ_LOGIC=qmrv "$LOGDIR/bins/cpu_default" 21 "$INP21" "$LOGDIR/bins/y2_default.bin" "$Y2_RECORDS" > "$LOGDIR/y2_default.log" 2>&1; r1=$?
    NQ_LOGIC=qmrv "$LOGDIR/bins/cpu_zero" 21 "$INP21" "$LOGDIR/bins/y2_zero.bin" "$Y2_RECORDS" > "$LOGDIR/y2_zero.log" 2>&1; r2=$?
    Y_T="$(field "$LOGDIR/y2_default.log" total_sum)"
    if [[ "$r1" == "0" && "$r2" == "0" && -s "$LOGDIR/bins/y2_default.bin" ]] && cmp -s "$LOGDIR/bins/y2_default.bin" "$LOGDIR/bins/y2_zero.bin" && grep -q "qmrv_idem=1 qmrv_noundo=1 qmrv_twocf=1 .*qmrv_posb=1 qmrv_slk=0" "$LOGDIR/y2_default.log" && grep -q "qmrv_idem=1 qmrv_noundo=1 qmrv_twocf=1 .*qmrv_posb=0 qmrv_slk=0" "$LOGDIR/y2_zero.log"; then
      pass "Y2_cpu_default_equals_posb0_per_record (first $Y2_RECORDS records of the N=21 input, total_sum=$Y_T)"
    else fail "Y2_cpu_default_vs_posb0" "rc=$r1/$r2, the per-record outputs differ or a log lacks its switches ($LOGDIR/y2_*.log)"; summary_exit; fi
    rm -f "$LOGDIR"/bins/cpu_zero "$LOGDIR"/bins/y2_*.bin
  else fail "Y2_gcc_build" "$(grep -i error "$LOGDIR/07_gcc.log" | head -2)"; summary_exit; fi
else info "Y2" "left out (Y2=0)"; fi
# RS: what QMRV_POSB rests on, over the whole input of every N that runs
[[ -x "$LOGDIR/bins/cpu_default" ]] || gcc -O2 -x c -o "$LOGDIR/bins/cpu_default" "$CU_SRC" -lm >> "$LOGDIR/07_gcc.log" 2>&1
[[ -x "$LOGDIR/bins/cpu_default" ]] || { fail "RS_gcc_build" "$(grep -i error "$LOGDIR/07_gcc.log" | head -2)"; summary_exit; }
for n in $(seq "$NMIN" "$NMAX"); do
  RIN="$(locate "${INGLOB[$n]:-constellations_N${n}_*sched394f.bin}")"; RL="$LOGDIR/rowscan_N${n}.log"
  if [[ -z "$RIN" || ! -s "$RIN" ]]; then fail "RS_N${n}_input" "no ${INGLOB[$n]:-constellations_N${n}_*sched394f.bin} here or under $SEARCH_ROOT: the scan of the input is what QMRV_POSB rests on"; continue; fi
  NQ_LOGIC=rowscan "$LOGDIR/bins/cpu_default" "$n" "$RIN" /dev/null > "$RL" 2>&1; rr=$?
  RLN="$(grep -m1 '^\[rowscan-done\]' "$RL")"
  if [[ "$rr" == "0" && "$RLN" == *"table_ne_masks=0 verdict=OK"* ]] && grep -q 'qmrv_posb=1 ' "$RL"; then pass "RS_N${n}_table_is_the_masks ($(echo "$RLN" | grep -o 'records=[0-9]*') $(echo "$RLN" | grep -o 'max_rows=[0-9]*') table_ne_masks=0; $(basename "$RIN"))"
  else fail "RS_N${n}_table_is_the_masks" "rc=$rr ${RLN:-$(tail -1 "$RL" | cut -c1-160)}"; fi
done
rm -f "$LOGDIR"/bins/cpu_default
[[ "$HARDFAIL" -gt 0 ]] && summary_exit

# ---------------------------------------------------------------------
# 3. G: -g NMIN NMAX through the .py
# ---------------------------------------------------------------------
printf 'cell\tN\tbinary\tshape\trecords\tkernel_ms\ttotal_sum\tresults_sha\tover_441\n' > "$TSV"
[[ -x "./$PY_BIN" ]] || { fail "G_py_binary" "./$PY_BIN is missing (the Codon build needs rev386_validation_helpers.py in this directory)"; summary_exit; }
apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr -d ' ')"; [[ -z "$apps" ]] || { fail "G_gpu_empty_before" "compute process(es) present: $apps"; summary_exit; }
banner "GPU: ./$PY_BIN -g $NMIN $NMAX"
CL="${REV}_crunner_logs"; [[ -d "$CL" ]] && mv "$CL" "${CL}.before_${TS}"
echo "time,sm_mhz,mem_mhz,power_w,temp_c,util_pct" > "$LOGDIR/clk_G.tsv"
( while true; do nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader,nounits 2>/dev/null; sleep "$CLK_INTERVAL"; done ) >> "$LOGDIR/clk_G.tsv" 2>/dev/null &
CLKPID=$!; G_START="$(date -Is)"; touch "$LOGDIR/.g_start"
"./$PY_BIN" -g "$NMIN" "$NMAX" > "$LOGDIR/g_stdout.log" 2>&1; G_RC=$?
kill "$CLKPID" 2>/dev/null; wait "$CLKPID" 2>/dev/null || true
cp -r "$CL" "$LOGDIR/" 2>/dev/null || true
grep -E '^ *2[0-9]:' "$LOGDIR/g_stdout.log" | sed 's/^/      /'
[[ "$G_RC" == "0" ]] && pass "G_run_rc0 (started $G_START)" || fail "G_run_rc" "rc=$G_RC ($(tail -1 "$LOGDIR/g_stdout.log" | cut -c1-160))"
if grep -qE 'crunner-input-missing|crunner-unsupported|count-mismatch' "$CL/dispatch.log" 2>/dev/null; then fail "G_dispatch_log" "$(grep -E 'crunner-input-missing|crunner-unsupported|count-mismatch' "$CL/dispatch.log" | head -1 | cut -c1-200)"; fi
read -r pw lo mhz secs <<< "$(power_of "$LOGDIR/clk_G.tsv")"; info "G_power" "${pw} W mean over ${secs} s, SM ${mhz} MHz"
declare -A GMS=()
for n in $(seq "$NMIN" "$NMAX"); do
  lg="$CL/crunner_${CU_BIN}_N${n}.log"; T="G${n}"
  [[ -s "$lg" ]] || { fail "$T" "no $lg"; continue; }
  kms="$(field "$lg" kernel_ms)"; tot="$(field "$lg" total_sum)"; recs="$(field "$lg" records)"
  out="$(ls -t /tmp/crunner_N${n}_results_reordered.bin /tmp/crunner_N${n}_results.bin 2>/dev/null | head -1)"; sha="-"
  [[ -n "$out" && "$out" -nt "$LOGDIR/.g_start" ]] && sha="$(sha256sum "$out" | cut -c1-16)"
  R="$(ratio "${kms:-0}" "${PROD[$n]}")"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$T" "$n" "$CU_BIN" "${BK}x${MB}" "${recs:-?}" "${kms:-?}" "${tot:-?}" "$sha" "$R" >> "$TSV"
  if [[ -n "$kms" && "$tot" == "${ORACLE[$n]}" ]] && grep -q '\[gpu-run-correctness\] MATCH' "$lg" && grep -q "\[gpu-config\] BLOCK=${BK} MAX_BLOCKS=${MB} " "$lg" && grep -q "claims=$(( ${recs:-0} + BK * MB )) " "$lg" && grep -q "\[gpu-logic\].*logic=qmrv .*qmrv_poploop=2 .*qmrv_order=1 qmrv_order_c=8 qmrv_idem=1 qmrv_noundo=1 qmrv_twocf=1 .*qmrv_posb=1 qmrv_slk=0" "$lg"; then
    pass "$T [N=$n, qmrv posb, ${BK}x${MB}, $recs records] kernel_ms=$kms ($(hms "$kms")) total_sum=$tot MATCH"; GMS[$n]="$kms"
  else fail "$T" "total_sum=${tot:-?} (oracle ${ORACLE[$n]}), kernel_ms=${kms:-?}, or the log lacks MATCH / BLOCK=${BK} MAX_BLOCKS=${MB} / claims / the switches ($lg)"; continue; fi
  [[ "${sha:0:8}" == "${BINSHA[$n]}" ]] && pass "${T}_results_sha_is_productions (${sha:0:8}; $out)" || fail "${T}_results_sha" "${sha} ($out), production's is ${BINSHA[$n]}"
  if band "$R" 0 "$ADOPT"; then pass "${T}_le_${ADOPT}_x_441 ($R x ${PROD[$n]} ms)"; else fail "${T}_not_le_${ADOPT}_x_441" "$R x ${PROD[$n]} ms"; unset "GMS[$n]"; fi
  if [[ -n "${T440[$n]:-}" ]]; then R4="$(ratio "$kms" "${T440[$n]}")"
    if band "$R4" 0.97 1.03; then pass "P_${T}_within_3pct_of_446 ($R4 x ${T440[$n]} ms)"; else info "P_${T}_outside_statement" "$R4 x 446's ${T440[$n]} ms (stated within 3 %)"; fi
  else
    if band "$R" 0.89 0.93; then pass "P_${T}_over_441_in_0.89_0.93 ($R)"; else info "P_${T}_outside_statement" "$R x 441 (stated 0.89 .. 0.93)"; fi
  fi
done
if [[ "$HARDFAIL" -eq 0 && "${#GMS[@]}" -eq "$(( NMAX - NMIN + 1 ))" ]]; then info "ADOPTION_RULE_MET" "447 is production for N=$NMIN .. $NMAX: $(for n in $(seq "$NMIN" "$NMAX"); do printf 'N=%s %s ms (%s)  ' "$n" "${GMS[$n]}" "$(hms "${GMS[$n]}")"; done)"
else info "ADOPTION_RULE_NOT_MET" "production stays 441"; fi
banner "Results"; python3 - "$TSV" <<'PYEOF' | tee "$LOGDIR/9_cells.txt"
import sys
rows=[l.rstrip('\n').split('\t') for l in open(sys.argv[1])]
w=[max(len(r[i]) for r in rows if i<len(r)) for i in range(len(rows[0]))]
for r in rows: print('  '.join(c.ljust(w[i]) for i,c in enumerate(r)))
PYEOF
echo "results: $TSV"
summary_exit
