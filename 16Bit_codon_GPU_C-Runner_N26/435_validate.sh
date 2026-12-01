#!/usr/bin/env bash
# 435_validate.sh -- TRIAL: the order of the row slots (QMRV_ORDER), screened at N=21 / N=22. Production stays 434.
#
# WHY: the census of the qmrv search (CPU, 2026-12-01) says 80 % of the scans lie in subtrees without a solution, and that the
#   one thing that changes the tree at no cost in a trip is WHICH row is taken among rows with equally few candidates: the lowest
#   slot. Centre-first slots: 0.889 x the trips at N=21, 0.911 at N=22, about 0.89 at N=23 (samples of ~1,000 records).
#
#   S0 static: the .py's 435 note, tags, table entry, 3/3 vs 434Py (when found); .cu kernel region sha == 419's, the code
#      region vs 434's .cu (when found), qmrv defaults are 431's and QMRV_ORDER defaults to 0                              HARD
#   S1 ptxas / S2-S8 SASS of the 426 kernels / S9 kernel_qmrv_gpu of the DEFAULT build == 431's (6bbf0c52, 663)            HARD
#   V  the variant binaries: c8 (-DQMRV_ORDER=1 -DQMRV_ORDER_C=8), c9, rev (-DQMRV_ORDER=2); frame / registers / size      INFO
#   CPU: rowscan of the inputs; every-R-th-record samples of the real N=21 / N=22 (/ N=23 when found) inputs;
#      Y1 census trips == the -DQMRV_STATS trips of process_queue_mrv (A and c8, N=21 sample)                               HARD
#      Y2 every variant's census == the QUEUE search per record, on every sample                                            HARD
#      the trip ratio of each variant on the real samples (what the GPU cells should show)                                  INFO
#   GPU, N=21, direct runs at 64 x 1120: A (default build) / c8 / c9 / rev. Each: oracle MATCH, claims, results.bin sha ==
#      production's aaee8e89 (HARD). P1-P3: the ratios against A.
#   GPU, N=22: the fastest N=21 variant, when it is <= 0.97 x A: oracle, sha 756cffdf (HARD); P4 against 431's G22.
#   ADOPTION: fastest <= 0.97 x A at N=21 and <= 0.97 x G22 at N=22, HARD 0 -> 436 makes it the -g default. Else 434 stays.
#
# USAGE -- where the N=21 / N=22 inputs are (they are also looked for under $HOME):
#   bash 435_validate.sh 2>&1 | tee 435_validate_stdout.log        (inside screen; detach with Ctrl+A then D -- NOT Ctrl+Z)
#   about 25 min (CPU stage about 10 min, GPU about 12 min). STATIC_ONLY=1, CPU_ONLY=1 (no GPU cell), S23=0 (no N=23 sample).

set -u
REV="435"
SKIP_BUILD="${SKIP_BUILD:-0}"; STATIC_ONLY="${STATIC_ONLY:-0}"; CPU_ONLY="${CPU_ONLY:-0}"; S23="${S23:-1}"
SEARCH_ROOT="${SEARCH_ROOT:-$HOME}"
PY_SRC="${PY_SRC:-435Py_kernel_maxd16_final.py}"; PY_BIN="${PY_BIN:-${PY_SRC%.py}}"
PREV_PY="${PREV_PY:-434Py_kernel_maxd16_final.py}"; PREV_CU="${PREV_CU:-434_kernel_maxd16.cu}"
CU_SRC="${CU_SRC:-435_kernel_maxd16.cu}"; CU_BIN="${CU_BIN:-435_kernel_maxd16}"; CPU_BIN="${CPU_BIN:-435_cpu}"
BK="${BK:-64}"; MB="${MB:-1120}"
KERNEL_SHA_419="3b67e26c23bf3454"; QMRV_SHA_427="${QMRV_SHA_P2:-6bbf0c52a0a8b55d}"; QMRV_REAL_427="${QMRV_REAL_P2:-663}"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"; CUOBJDUMP="${CUOBJDUMP:-/usr/local/cuda/bin/cuobjdump}"; CODON="${CODON:-codon}"; ARCH="${ARCH:-sm_86}"; GCC="${GCC:-gcc}"
CLK_INTERVAL="${CLK_INTERVAL:-5}"; THREADS="${THREADS:-$((BK * MB))}"; SASS_CHECK="${SASS_CHECK:-1}"; NSL="${NSL:-25}"
declare -A ORACLE=([21]="${ORACLE21:-314666222712}" [22]="${ORACLE22:-2691008701644}" [23]="${ORACLE23:-24233937684440}")
declare -A PROD=([21]=44939.039 [22]=374752.969 [23]=3267238.000)          # 431 (qmrv p2, 64 x 1120)
declare -A BINSHA=([21]="${BINSHA21:-aaee8e8926b718e2}" [22]="${BINSHA22:-756cffdfaf5043e6}" [23]="${BINSHA23:-b56eeda55a03adae}")     # stride 71,680 (431)
declare -A EVERY=([21]="${EVERY21:-2000}" [22]="${EVERY22:-28000}" [23]="${EVERY23:-88000}")                # the samples: every R-th record of the input
declare -A VDEF=([A]="" [c8]="-DQMRV_ORDER=1 -DQMRV_ORDER_C=8" [c9]="-DQMRV_ORDER=1 -DQMRV_ORDER_C=9" [rev]="-DQMRV_ORDER=2")
declare -A VTRIP21=([c8]=0.8894 [c9]=0.8920 [rev]=0.9396)                  # the trip ratios of Claude's own N=21 sample (953 records)
VARIANTS="${VARIANTS:-c8 c9 rev}"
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
declare -A INP
for n in 21 22 23; do
  INP[$n]="$(locate "constellations_N${n}_*.bin.soa_ref_361.bin.*sched394f.bin")"
  if [[ -n "${INP[$n]}" && -s "${INP[$n]}" ]]; then pass "input_located[N=$n] ${INP[$n]} ($(nrec "${INP[$n]}") records)"
  elif [[ "$n" == "23" ]]; then info "input_located[N=23]" "not found (the N=23 sample is skipped)"
  else fail "input_located[N=$n]" "no constellations_N${n}_*.sched394f.bin here or under $SEARCH_ROOT"; fi
done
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
[[ -f "$PREV_PY" ]] || PREV_PY="$(find "$SEARCH_ROOT" -name 434Py_kernel_maxd16_final.py 2>/dev/null | head -1)"
if [[ -n "$PREV_PY" && -f "$PREV_PY" ]]; then
  py_code_region "$PREV_PY" > "/tmp/${REV}_prev_code.py"
  PR_=$(diff "/tmp/${REV}_prev_code.py" "$CODE" | grep -c '^<' || true); PA_=$(diff "/tmp/${REV}_prev_code.py" "$CODE" | grep -c '^>' || true)
  [[ "$PR_" == "3" && "$PA_" == "3" ]] && pass "py_diff_fingerprint_vs_434Py (removed=3 added=3 EXECUTABLE lines: the two tags and the binary name; $PREV_PY)" || fail "py_diff_fingerprint_vs_434Py" "removed=$PR_ added=$PA_, expected 3/3"
else info "py_diff_fingerprint_vs_434Py" "skipped (434Py not found)"; fi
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
[[ -f "$PREV_CU" ]] || PREV_CU="$(find "$SEARCH_ROOT" -name 434_kernel_maxd16.cu 2>/dev/null | head -1)"
if [[ -n "$PREV_CU" && -f "$PREV_CU" ]]; then
  cu_code_region "$PREV_CU" > "/tmp/${REV}_prev_code.cu"
  CR_=$(diff "/tmp/${REV}_prev_code.cu" "/tmp/${REV}_cur_code.cu" | grep -c '^<' || true); CA_=$(diff "/tmp/${REV}_prev_code.cu" "/tmp/${REV}_cur_code.cu" | grep -c '^>' || true)
  [[ "$CR_" == "7" && "$CA_" == "174" ]] && pass "cu_code_region_vs_434 (removed=$CR_ added=$CA_ code lines, comments aside: QMRV_ORDER, the census; $PREV_CU)" || fail "cu_code_region_vs_434" "removed=$CR_ added=$CA_, expected 7/174"
else info "cu_code_region_vs_434" "skipped (434 .cu not found)"; fi
grep -qE '^#define QMRV_FORCED 0\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_K 8\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_CKPT 0\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_POPLOOP 2\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_COVER 1\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_ORDER 0\b' "/tmp/${REV}_cur_code.cu" && pass "cu_qmrv_defaults_are_431s (K 8, FORCED 0, CKPT 0, POPLOOP 2, COVER 1, ORDER 0)" || fail "cu_qmrv_defaults" "the defaults are not 431's"
grep -q "rev${REV} " "$CU_SRC" && pass "cu_header_note_present" || fail "cu_header_note_present" "no rev${REV} note"
mkdir -p "$LOGDIR/sass" "$LOGDIR/bins" "$LOGDIR/cpu"; pass "logdir_created[$LOGDIR]"
for v in A $VARIANTS; do
  "$GCC" -O2 -fopenmp -x c ${VDEF[$v]} -o "${CPU_BIN}_$v" "$CU_SRC" -lm > "$LOGDIR/cpu/gcc_$v.log" 2>&1; [[ -x "${CPU_BIN}_$v" ]] && pass "cpu_build[${CPU_BIN}_$v] ${VDEF[$v]}" || fail "cpu_build[$v]" "$(grep -i error "$LOGDIR/cpu/gcc_$v.log" | head -3)"
done
for v in A c8; do "$GCC" -O2 -DQMRV_STATS -x c ${VDEF[$v]} -o "${CPU_BIN}_stats_$v" "$CU_SRC" -lm >> "$LOGDIR/cpu/gcc_$v.log" 2>&1; [[ -x "${CPU_BIN}_stats_$v" ]] || fail "cpu_build_stats[$v]" "see $LOGDIR/cpu/gcc_$v.log"; done
SLC="${SLC:-$(locate '419_n25_sliceC_1024.bin')}"
FREE_GB="$(df -BG . | awk 'NR==2{gsub("G","",$4); print $4}')"; [[ "${FREE_GB:-0}" -ge 2 ]] && pass "disk_free_${FREE_GB}G" || fail "disk" "only ${FREE_GB} GB free"
if [[ "$FAIL" -gt 0 ]]; then echo; echo "===== ${REV} static summary ====="; echo "OK=$PASS FAIL=$FAIL"; for c in "${FAILED_CHECKS[@]}"; do echo "  - $c"; done; exit 1; fi
if [[ "$STATIC_ONLY" == "1" ]]; then echo; echo "===== ${REV} STATIC_ONLY ====="; echo "OK=$PASS FAIL=$FAIL"; exit 0; fi

# ---------------------------------------------------------------------
# 2. CPU: rowscan, the samples, the census (Y1, Y2), the trip ratios
# ---------------------------------------------------------------------
banner "CPU: the census of the search on samples of the real inputs"
{ echo "=== $REV env (pre) $(date -Is) ==="; uname -a; nproc; nvidia-smi 2>&1; df -h . 2>&1; free -g 2>&1; } > "$LOGDIR/00_env_pre.txt" 2>&1
NS="21 22"; [[ "$S23" == "1" && -n "${INP[23]}" && -s "${INP[23]}" ]] && NS="21 22 23"
for n in $NS; do
  out="$(NQ_LOGIC=rowscan "./${CPU_BIN}_A" "$n" "${INP[$n]}" /dev/null 2> "$LOGDIR/cpu/rowscan_N$n.err" | grep '^\[rowscan-done\]')"; echo "$out" > "$LOGDIR/cpu/rowscan_N$n.txt"
  [[ "$out" == *"verdict=OK"* ]] && pass "RS_N$n ($(echo "$out" | grep -o 'records=[0-9]*\|min_rows=[0-9]*\|max_rows=[0-9]*\|cover_exceeds_rows=[0-9]*' | tr '\n' ' '))" || { fail "RS_N$n" "${out:-no rowscan line}"; summary_exit; }
  python3 - "${INP[$n]}" "$LOGDIR/cpu/sample_N$n.bin" "${EVERY[$n]}" <<'PYEOF'
import sys, os
src, dst, every = sys.argv[1], sys.argv[2], int(sys.argv[3])
m = os.path.getsize(src) // 28
with open(src, 'rb') as f, open(dst, 'wb') as g:
    for i in range(every // 2, m, every):
        f.seek(i * 28); g.write(f.read(28))
PYEOF
  info "sample[N=$n]" "every ${EVERY[$n]}-th record of $(basename "${INP[$n]}"): $(nrec "$LOGDIR/cpu/sample_N$n.bin") records"
done
# every job in the background: one thread each (the census), the queue reference with OpenMP
T0=$(date +%s)
for n in $NS; do
  ( NQ_LOGIC=queue "./${CPU_BIN}_A" "$n" "$LOGDIR/cpu/sample_N$n.bin" "$LOGDIR/cpu/queue_N$n.bin" > "$LOGDIR/cpu/queue_N$n.log" 2>&1 ) &
  for v in A $VARIANTS; do ( NQ_LOGIC=census "./${CPU_BIN}_$v" "$n" "$LOGDIR/cpu/sample_N$n.bin" "$LOGDIR/cpu/census_${v}_N$n.bin" > "$LOGDIR/cpu/census_${v}_N$n.log" 2>&1 ) & done
done
for v in A c8; do ( NQ_LOGIC=qmrv "./${CPU_BIN}_stats_$v" 21 "$LOGDIR/cpu/sample_N21.bin" "$LOGDIR/cpu/stats_${v}_N21.bin" > "$LOGDIR/cpu/stats_${v}_N21.log" 2>&1 ) & done
wait
info "cpu_stage" "$(( $(date +%s) - T0 )) s"
cfield() { grep '^\[census\]' "$1" 2>/dev/null | grep -o " $2=[0-9]*" | head -1 | cut -d= -f2; }
for v in A c8; do
  ct="$(cfield "$LOGDIR/cpu/census_${v}_N21.log" trips)"; st="$(grep -o 'trips=[0-9]*' "$LOGDIR/cpu/stats_${v}_N21.log" | head -1 | cut -d= -f2)"
  cs="$(cfield "$LOGDIR/cpu/census_${v}_N21.log" scans)"; ss="$(grep -o 'scans=[0-9]*' "$LOGDIR/cpu/stats_${v}_N21.log" | head -1 | cut -d= -f2)"
  [[ -n "$ct" && "$ct" == "$st" && "$cs" == "$ss" ]] && pass "Y1_census_trips_equal_the_kernel_counters[$v, N=21 sample] (trips $ct, scans $cs)" || { fail "Y1_census_vs_counters[$v]" "census trips=${ct:-?} scans=${cs:-?}, QMRV_STATS trips=${st:-?} scans=${ss:-?}"; summary_exit; }
done
declare -A CTRIP
for n in $NS; do
  for v in A $VARIANTS; do
    CTRIP[$v,$n]="$(cfield "$LOGDIR/cpu/census_${v}_N$n.log" trips)"
    if [[ -s "$LOGDIR/cpu/queue_N$n.bin" ]] && cmp -s "$LOGDIR/cpu/queue_N$n.bin" "$LOGDIR/cpu/census_${v}_N$n.bin"; then pass "Y2_${v}_equals_queue_per_record[N=$n sample] (trips ${CTRIP[$v,$n]} = $(ratio "${CTRIP[$v,$n]:-0}" "${CTRIP[A,$n]:-0}") x A)"
    else fail "Y2_${v}_per_record[N=$n]" "the census of variant $v differs from the queue search on the N=$n sample ($(tail -1 "$LOGDIR/cpu/census_${v}_N$n.log" | cut -c1-160))"; summary_exit; fi
  done
  python3 - "$LOGDIR/cpu/census_A_N$n.log" <<'PYEOF' | tee "$LOGDIR/cpu/census_table_N$n.txt"
import sys, re
tot = {}; rows = []
for l in open(sys.argv[1]):
    if l.startswith('[census]'): tot = dict(re.findall(r'(\w+)=(-?\d+)', l))
    elif l.startswith('[census-rows]'): rows.append(dict(re.findall(r'(\w+)=(-?\d+)', l)))
S = int(tot['scans']); p = lambda x: "%5.1f%%" % (100.0 * int(x) / S)
print("  census N=%s, %s records (production order): scans %s, trips %s" % (tot['N'], tot['records'], tot['scans'], tot['trips']))
print("    commit %s (one child %s)  dead: row %s, column %s  leaves: counting %s, empty %s  IN SUBTREES WITHOUT A SOLUTION %s" % (
    p(tot['commit']), p(tot['commit_one_child']), p(tot['dead_row']), p(tot['dead_cover']), p(tot['leaf_pos']), p(tot['leaf0']), p(tot['barren_scans'])))
print("    rows_left   scans   commit    dead    | roots of solution-free subtrees: scans in them, scans a root")
for r in rows:
    sc = int(r['scans']); br = int(r['barren_roots'])
    if sc * 1000 < S and int(r['barren_scans']) * 1000 < S: continue
    print("    %9s %7s %8s %7s    | %7s %8.1f" % (r['rows_left'], p(sc), p(r['commit']), p(int(r['dead_row']) + int(r['dead_cover'])), p(r['barren_scans']), int(r['barren_scans']) / br if br else 0))
PYEOF
done
if [[ -n "$SLC" && -s "$SLC" ]]; then
  nc=64; [[ "$(nrec "$SLC")" -lt "$nc" ]] && nc="$(nrec "$SLC")"
  NQ_LOGIC=queue "./${CPU_BIN}_A" "$NSL" "$SLC" "$LOGDIR/cpu/ref_C.bin" "$nc" > "$LOGDIR/cpu/ref_C.log" 2>&1
  for v in A $VARIANTS; do NQ_LOGIC=qmrv "./${CPU_BIN}_$v" "$NSL" "$SLC" "$LOGDIR/cpu/qmrv_C_$v.bin" "$nc" > "$LOGDIR/cpu/qmrv_C_$v.log" 2>&1
    cmp -s "$LOGDIR/cpu/ref_C.bin" "$LOGDIR/cpu/qmrv_C_$v.bin" && pass "Y3_cpu_qmrv_${v}_equals_queue_sliceC ($nc records of N=25: 18 rows, every slot used)" || { fail "Y3_cpu_qmrv_${v}_sliceC" "differs from the queue search"; summary_exit; }; done
else info "Y3_sliceC" "skipped (419_n25_sliceC_1024.bin not found)"; fi
if [[ "$CPU_ONLY" == "1" ]]; then info "CPU_ONLY" "no GPU cell"; summary_exit; fi

# ---------------------------------------------------------------------
# 3. Build, ptxas (S1), SASS (S2-S9), the variants (V)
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
  [[ "$FR" == "112" && "$SP" == "0 bytes spill stores, 0 bytes spill loads" ]] && pass "S1_ptxas_qmrv_frame112_spill0_regs${RG} (430 p2: 112 / 48)" || { fail "S1_ptxas_qmrv" "frame=${FR:-?}B regs=${RG:-?} ${SP:-no ptxas line}"; summary_exit; }
fi
"$CUOBJDUMP" -sass "./$CU_BIN" > "$LOGDIR/sass/${CU_BIN}.txt" 2>&1
if [[ "$SASS_CHECK" == "1" ]]; then
for trip in "kernel_dfs_iter_gpu_maxd16ILi402E:821302f227dcd160:446:S2_402" "kernel_dfs_iter_gpu_maxd16ILi403E:e940cb96e5e65fc4:445:S3_403" "kernel_dfs_iter_gpu_maxd16ILi423E:c8316e183df391d7:447:S4_423" "kernel_dfs_iter_gpu_maxd16ILi424E:f60ecee7eab9450b:447:S5_424" "kernel_dfs_iter_gpu_maxd16ILi425E:4e3b9e8f0366db1a:454:S6_425" "kernel_queue_gpu:66d7b91957692186:355:S8_queue"; do IFS=: read -r fn want wreal tag <<< "$trip"
  read -r N_SHA N_REAL N_LOOP N_TOT <<< "$(sass_stat "$LOGDIR/sass/${CU_BIN}.txt" "$fn" LDL.64)"
  [[ "$N_SHA" == "$want" && "$N_REAL" == "$wreal" ]] && pass "${tag}_sass_is_426s (sha $N_SHA, real $N_REAL)" || { fail "${tag}_sass_differs_from_426" "sha $N_SHA real $N_REAL, recorded $want / $wreal: stop"; summary_exit; }
done
read -r N_SHA N_REAL N_LOOP N_TOT <<< "$(sass_stat "$LOGDIR/sass/${CU_BIN}.txt" "kernel_qmrv_gpu" LDL)"
[[ "$N_SHA" == "$QMRV_SHA_427" && "$N_REAL" == "$QMRV_REAL_427" ]] && pass "S9_qmrv_sass_is_431s (sha $N_SHA, real $N_REAL: the production kernel)" || { fail "S9_qmrv_sass_differs_from_431" "sha $N_SHA real $N_REAL, recorded $QMRV_SHA_427 / $QMRV_REAL_427 -- not the kernel 427 validated: stop"; summary_exit; }
for trip in "kernel_refill_gpu:1fa851e7544fbab9:S7_refill" "kernel_mrv_gpu:500eb8a37ec40f49:S7_mrv"; do IFS=: read -r fn want tag <<< "$trip"
  read -r N_SHA N_REAL N_LOOP N_TOT <<< "$(sass_stat "$LOGDIR/sass/${CU_BIN}.txt" "$fn" LDL)"; [[ "$N_SHA" == "$want" ]] && pass "${tag}_sass_is_426s (sha $N_SHA)" || info "${tag}_sass" "sha $N_SHA, recorded $want (not on the -g path)"; done
fi
for v in $VARIANTS; do
  if [[ "$SKIP_BUILD" != "1" || ! -x "${CU_BIN}_$v" ]]; then rm -f "${CU_BIN}_$v"; "$NVCC" -O3 -arch="$ARCH" -lineinfo -Xptxas -v ${VDEF[$v]} -o "${CU_BIN}_$v" "$CU_SRC" -lcuda > "$LOGDIR/05_nvcc_${REV}_$v.log" 2>&1; fi
  [[ -x "${CU_BIN}_$v" ]] || { fail "nvcc_build[$v]" "$(grep -i error "$LOGDIR/05_nvcc_${REV}_$v.log" | head -3)"; summary_exit; }
  "$CUOBJDUMP" -sass "./${CU_BIN}_$v" > "$LOGDIR/sass/${CU_BIN}_$v.txt" 2>&1
  ptx_stats "kernel_qmrv_gpu" "$LOGDIR/05_nvcc_${REV}_$v.log"; read -r N_SHA N_REAL N_LOOP N_TOT <<< "$(sass_stat "$LOGDIR/sass/${CU_BIN}_$v.txt" "kernel_qmrv_gpu" LDL)"
  pass "nvcc_build[${CU_BIN}_$v] ${VDEF[$v]}"
  info "V_$v" "kernel_qmrv_gpu: frame ${FR:-?} B, ${SP:-?}, ${RG:-?} registers, $N_REAL instructions (production: 112 B, 48 registers, $QMRV_REAL_427), sha $N_SHA"
done
if [[ "$SKIP_BUILD" != "1" && -s rev386_validation_helpers.py ]]; then rm -f "$PY_BIN"; "$CODON" build -release "$PY_SRC" > "$LOGDIR/06_codon_${REV}.log" 2>&1
  [[ -x "$PY_BIN" ]] && pass "CB_codon_build[$PY_BIN]" || { fail "CB_codon_build" "$(tail -3 "$LOGDIR/06_codon_${REV}.log")"; summary_exit; }
else info "CB_codon_build" "skipped (rev386_validation_helpers.py is not in this directory, or SKIP_BUILD=1); the .py differs from 434Py in two tags and the binary name"; fi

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
# 4. GPU cells (direct runs, NQ_LOGIC=qmrv, 64 x 1120)
# ---------------------------------------------------------------------
printf 'cell\tN\tlogic\tmax_blocks\trecords\tkernel_ms\ttotal_sum\tprevious_ms\tratio_vs_previous\tresults_sha\tstart\n' > "$TSV"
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
  C_SHA="$(sha256sum "$out" 2>/dev/null | cut -c1-16)"
  rm -f "$out"
  if [[ "$rc" == "0" && -n "$kms" && "$tot" == "$exp" ]] && grep -q '\[gpu-run-correctness\] MATCH' "$lg" && grep -q "\[gpu-config\] BLOCK=${bk} MAX_BLOCKS=${mb} " "$lg" && grep -q "claims=$(( ${recs:-0} + bk * mb )) " "$lg" && [[ "$C_SHA" == "${BINSHA[$n]}" ]]; then
    pass "${tag} [$(grep -o 'qmrv_order=[0-9]* qmrv_order_c=[-0-9]*' "$lg" | head -1), N=$n, ${bk}x${mb}] kernel_ms=$kms ($(hms "$kms")) total_sum=$tot MATCH, results.bin sha ${C_SHA:0:8} = production's | ${pw} W mean, ${lo} s below 200 W, SM ${mhz} MHz"; C_MS="$kms"
  else fail "${tag}" "rc=$rc total_sum=${tot:-?} expected $exp, results sha ${C_SHA:-?} expected ${BINSHA[$n]} ($(tail -1 "$lg" | cut -c1-160))"; return 1; fi
}
banner "GPU, N=21: A (the default build = production) and the slot orders, direct runs at ${BK}x${MB}"
declare -A CMS
run_cell A21 "$CU_BIN" 21 "${INP[21]}" "${ORACLE[21]}" "$BK" "$MB" 20m || summary_exit
CMS[A]="$C_MS"; RA="$(ratio "$C_MS" "${PROD[21]}")"
if band "$RA" 0.97 1.03; then pass "A21_within_3pct_of_434 ($RA x 44,939.039 ms)"; else fail "A21_not_within_3pct_of_434" "$RA: the default build is production's kernel -- the machine is not in its usual state; the ratios below are against this A"; fi
BEST=""; BEST_MS=""
for v in $VARIANTS; do
  run_cell "${v}_21" "${CU_BIN}_$v" 21 "${INP[21]}" "${ORACLE[21]}" "$BK" "$MB" 20m || continue
  CMS[$v]="$C_MS"; rs="$(ratio "$C_MS" "${CMS[A]}")"; tr="$(ratio "${CTRIP[$v,21]:-0}" "${CTRIP[A,21]:-1}")"
  case "$v" in c8) lo=0.86; hi=0.92; pn=P1;; c9) lo=0.86; hi=0.92; pn=P2;; rev) lo=0.91; hi=0.97; pn=P3;; *) lo=0; hi=9; pn=Px;; esac
  if band "$rs" "$lo" "$hi"; then pass "${pn}_${v}_over_A_in_${lo}_${hi} ($rs; trips on the real sample $tr, on Claude's sample ${VTRIP21[$v]:-?})"
  elif [[ "$pn" == "P1" ]] && band "$rs" 0.95 9; then fail "${pn}_REFUTED_${v}_over_A" "$rs >= 0.95 (stated 0.86 .. 0.92; trips $tr)"
  else info "${pn}_${v}_outside_statement" "$v / A = $rs, stated $lo .. $hi (trips on the real sample $tr)"; fi
  if [[ "$v" != "rev" ]] && { [[ -z "$BEST_MS" ]] || awk -v a="$C_MS" -v b="$BEST_MS" 'BEGIN{exit !(a<b)}'; }; then BEST="$v"; BEST_MS="$C_MS"; fi
done
ADOPT=0
if [[ -n "$BEST" && "$HARDFAIL" -eq 0 ]] && band "$(ratio "$BEST_MS" "${CMS[A]}")" 0 0.97; then
  banner "GPU, N=22: $BEST (the fastest order at N=21: $(ratio "$BEST_MS" "${CMS[A]}") x A)"
  if run_cell "${BEST}_22" "${CU_BIN}_$BEST" 22 "${INP[22]}" "${ORACLE[22]}" "$BK" "$MB" 30m; then
    r22="$(ratio "$C_MS" "${PROD[22]}")"; t22="$(ratio "${CTRIP[$BEST,22]:-0}" "${CTRIP[A,22]:-1}")"
    if band "$r22" 0.88 0.94; then pass "P4_${BEST}_N22_over_431_G22_in_0.88_0.94 ($r22; trips on the real sample $t22)"; else info "P4_outside_statement" "$BEST N=22 / 431's G22 = $r22, stated 0.88 .. 0.94 (trips $t22)"; fi
    band "$r22" 0 0.97 && ADOPT=1
  fi
else info "N22_cell" "skipped (no order at <= 0.97 x A, or a HARD failure)"; fi
if [[ "$ADOPT" == "1" && "$HARDFAIL" -eq 0 ]]; then info "ADOPTION_RULE_MET" "slot order $BEST (${VDEF[$BEST]}): N=21 $(ratio "$BEST_MS" "${CMS[A]}") x A, N=22 $r22 x 431's G22 -> 436 makes it the default of the -g path and runs -g 21 23"
else info "ADOPTION_RULE_NOT_MET" "434 stays production"; fi
banner "Results"; python3 - "$TSV" <<'PYEOF' | tee "$LOGDIR/9_cells.txt"
import sys
rows=[l.rstrip('\n').split('\t') for l in open(sys.argv[1])]
w=[max(len(r[i]) for r in rows if i<len(r)) for i in range(len(rows[0]))]
for r in rows: print('  '.join(c.ljust(w[i]) for i,c in enumerate(r)))
PYEOF
echo "results: $TSV"
summary_exit
