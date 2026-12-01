#!/usr/bin/env bash
# 437_validate.sh -- TRIAL: one preset queen fewer (-pq5 at N=21, -pq6 at N=22). The kernel is 436's; production stays 436.
#
# WHY: the records are the board after the preset queens, placed row by row from the top by the generator. With one fewer, the
#   kernel's search (fewest candidates, centre first) owns one more row. CPU count, trips per solution with 436's order:
#   N=21 0.909 (5 queens against 6), N=22 0.913 (6 against 7), N=23 0.935 (6 against 7). Nothing changes in the kernel.
#
#   S0 static: the .py's 437 note, tags, table entry, 5/21 vs 436Py (when found), the -pq flags; .cu kernel region sha == 419's,
#      code region 0/0 vs 436's .cu (when found); helper module, the production inputs and the three pipeline scripts HERE  HARD
#   S1 ptxas / S2-S8 SASS of the 426 kernels / S9 kernel_qmrv_gpu == 436's (7acf5954, 697) / S10 -DQMRV_ORDER=0 == 431's      HARD
#   RS rowscan of the production inputs; Y2 CPU qmrv == queue on slice C (when found)                                         HARD
#   A21 ./437Py -g 21 21        : production as it is (oracle, results.bin sha aaee8e89, within 3 % of 436's G21)             HARD
#   T21 ./437Py -g 21 21 -pq5   : builds constellations_N21_5.* (188,147 records, 16 rows) and runs them                      
#   T22 ./437Py -g 22 22 -pq6   : builds constellations_N22_6.* (2,932,689 records, 16 rows) and runs them
#      each: the dispatch names the new input, qmrv / order 1 c 8 / 64 x 1120, the record count, claims, oracle MATCH        HARD
#      P1 T21 / A21 in 0.87 .. 0.95;  P2 T22 / 436's G22 in 0.87 .. 0.95
#   CPU, after the cells: rowscan of the new inputs (HARD); samples of the new and the production inputs: census per record ==
#      the queue search (HARD); trips per solution, new / production (what the cells should have shown)                      INFO
#   ADOPTION: T21 and T22 both <= 0.97, HARD 0 -> 438 makes these presets the default and runs -g 21 23. Else 436 stays.
#
# USAGE -- in the PRODUCTION directory:  bash 437_validate.sh 2>&1 | tee 437_validate_stdout.log     (inside screen)
#   about 20 min (input builds included). STATIC_ONLY=1, SKIP_BUILD=1.

set -u
REV="437"
SKIP_BUILD="${SKIP_BUILD:-0}"; STATIC_ONLY="${STATIC_ONLY:-0}"; NMIN="${NMIN:-21}"; NMAX="${NMAX:-22}"; TIMEOUT_DURATION="${TIMEOUT_DURATION:-3h}"; SIDE="${SIDE:-0}"; D25="${D25:-0}"
SEARCH_ROOT="${SEARCH_ROOT:-$HOME}"
PY_SRC="${PY_SRC:-437Py_kernel_maxd16_final.py}"; PY_BIN="${PY_BIN:-${PY_SRC%.py}}"
PREV_PY="${PREV_PY:-436Py_kernel_maxd16_final.py}"; PREV_CU="${PREV_CU:-436_kernel_maxd16.cu}"
CU_SRC="${CU_SRC:-437_kernel_maxd16.cu}"; CU_BIN="${CU_BIN:-437_kernel_maxd16}"; CPU_BIN="${CPU_BIN:-437_cpu}"; P3_BIN="${P3_BIN:-437_qmrv_p3}"; O0_BIN="${O0_BIN:-437_qmrv_order0}"
CRLOG="${CRLOG:-437_crunner_logs}"; BK="${BK:-64}"; MB="${MB:-1120}"
KERNEL_SHA_419="3b67e26c23bf3454"; QMRV_SHA_427="${QMRV_SHA_C8:-7acf595459d4b7a3}"; QMRV_REAL_427="${QMRV_REAL_C8:-697}"; QMRV_SHA_431="${QMRV_SHA_P2:-6bbf0c52a0a8b55d}"; QMRV_REAL_431="${QMRV_REAL_P2:-663}"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"; CUOBJDUMP="${CUOBJDUMP:-/usr/local/cuda/bin/cuobjdump}"; CODON="${CODON:-codon}"; ARCH="${ARCH:-sm_86}"; GCC="${GCC:-gcc}"
CLK_INTERVAL="${CLK_INTERVAL:-5}"; THREADS="${THREADS:-$((BK * MB))}"; SASS_CHECK="${SASS_CHECK:-1}"; NSL="${NSL:-25}"
declare -A ORACLE=([21]="${ORACLE21:-314666222712}" [22]="${ORACLE22:-2691008701644}" [23]="${ORACLE23:-24233937684440}" [24]=227514171973736 [25]=2207893435808352)
declare -A PROD=([21]=40238.012 [22]=343269.938 [23]=2987220.000 [24]=29796346 [25]=728149056)          # 431 (qmrv p2, 64 x 1120) for 21..24; 419-r3 (dfs) for 25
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
if [[ -s rev386_validation_helpers.py ]]; then pass "helper_module_here[rev386_validation_helpers.py]"; else fail "helper_module_here" "rev386_validation_helpers.py is not in this directory (found in: $(where rev386_validation_helpers.py)) -- run 437 in the production directory: copy $PY_SRC, $CU_SRC and this script there"; fi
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
[[ -f "$PREV_PY" ]] || PREV_PY="$(find "$SEARCH_ROOT" -name 436Py_kernel_maxd16_final.py 2>/dev/null | head -1)"
if [[ -n "$PREV_PY" && -f "$PREV_PY" ]]; then
  py_code_region "$PREV_PY" > "/tmp/${REV}_prev_code.py"
  PR_=$(diff "/tmp/${REV}_prev_code.py" "$CODE" | grep -c '^<' || true); PA_=$(diff "/tmp/${REV}_prev_code.py" "$CODE" | grep -c '^>' || true)
  [[ "$PR_" == "5" && "$PA_" == "21" ]] && pass "py_diff_fingerprint_vs_436Py (removed=5 added=21 EXECUTABLE lines: tags, binary name, the -pq flags, the filter by depth; $PREV_PY)" || fail "py_diff_fingerprint_vs_436Py" "removed=$PR_ added=$PA_, expected 5/21"
else info "py_diff_fingerprint_vs_436Py" "skipped (436Py not found)"; fi
grep -qF 'elif tok=="-pq6":' "$CODE" && grep -qF 'CRUNNER_FILTER_DEPTH=required_maxd' "$CODE" && grep -qF 'fdepth:int=CRUNNER_FILTER_DEPTH if CRUNNER_FILTER_DEPTH>0 else (14 if N<=22 else (15 if N==23 else (16 if N==24 else 17)))' "$CODE" && pass "source_has_the_pq_flags_and_the_filter_by_depth" || fail "source_pq" "the 437 change is not in the .py"
for sc in 363_filter_maxd14_only.py 413_filter_maxd16_only.py 394f_permute_soa7.py; do
  if [[ ! -s "$sc" ]]; then src="$(find "$SEARCH_ROOT" -name "$sc" -size +0 2>/dev/null | head -1)"; [[ -n "$src" ]] && cp -n "$src" . && info "script_copied_here" "$sc (from $src): the input build of -g needs it in this directory"; fi
  [[ -s "$sc" ]] && pass "script_here[$sc]" || fail "script_here[$sc]" "not in this directory and not found under $SEARCH_ROOT: -g cannot build the new inputs"
done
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
[[ -f "$PREV_CU" ]] || PREV_CU="$(find "$SEARCH_ROOT" -name 436_kernel_maxd16.cu 2>/dev/null | head -1)"
if [[ -n "$PREV_CU" && -f "$PREV_CU" ]]; then
  cu_code_region "$PREV_CU" > "/tmp/${REV}_prev_code.cu"
  CR_=$(diff "/tmp/${REV}_prev_code.cu" "/tmp/${REV}_cur_code.cu" | grep -c '^<' || true); CA_=$(diff "/tmp/${REV}_prev_code.cu" "/tmp/${REV}_cur_code.cu" | grep -c '^>' || true)
  [[ "$CR_" == "0" && "$CA_" == "0" ]] && pass "cu_code_region_is_436s (removed=0 added=0 code lines, comments aside; $PREV_CU)" || fail "cu_code_region_is_436s" "removed=$CR_ added=$CA_, expected 0/0"
else info "cu_code_region_is_436s" "skipped (436 .cu not found)"; fi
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
[[ "$N_SHA" == "$QMRV_SHA_427" && "$N_REAL" == "$QMRV_REAL_427" ]] && pass "S9_qmrv_sass_is_436s (sha $N_SHA, real $N_REAL: the production kernel)" || { fail "S9_qmrv_sass_differs_from_435_c8" "sha $N_SHA real $N_REAL, recorded $QMRV_SHA_427 / $QMRV_REAL_427 -- not the kernel 435 measured: stop"; summary_exit; }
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
# 4. Cells through the .py: A21 (production), T21 (-pq5), T22 (-pq6)
# ---------------------------------------------------------------------
printf 'cell\tN\tflag\tinput\trecords\tkernel_ms\ttotal_sum\treference_ms\tratio\tresults_sha\tstart\n' > "$TSV"
dlog="$CRLOG/dispatch.log"
declare -A EXPREC=([21,-pq5]="${EXPREC21:-188147}" [22,-pq6]="${EXPREC22:-2932689}" [23,-pq6]=4145833)
tcell() { # TAG N FLAG(or "") TIMEOUT -> C_MS, C_IN
  local tag="$1" n="$2" flag="$3" to="$4" LG="$LOGDIR/cell_$1.log" src="$CRLOG/crunner_${CU_BIN}_N$2.log"
  C_MS=""; C_IN=""
  local apps; apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr -d ' ')"
  if [[ -n "$apps" ]]; then fail "${tag}_gpu_empty_before" "compute process(es) present: $apps"; return 1; fi
  local before=0; [[ -f "$dlog" ]] && before="$(wc -l < "$dlog")"
  rm -f "$src" "/tmp/crunner_N${n}_results.bin"
  echo "time,sm_mhz,mem_mhz,power_w,temp_c,util_pct" > "$LOGDIR/clk_${tag}.tsv"
  ( while true; do nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader,nounits 2>/dev/null; sleep "$CLK_INTERVAL"; done ) >> "$LOGDIR/clk_${tag}.tsv" 2>/dev/null &
  local clkpid=$! start; start="$(date -Is)"; info "${tag}_start" "$start  ./$PY_BIN -g $n $n $flag"
  env -u NQ_PAD_MB -u NQ_CARVEOUT -u NQ_EXTRA_CTX -u NQ_LAYOUT -u NQ_LOGIC -u NQ_REC_OUT -u NQ_HELPER_CTX -u NQ_HELPER_MB -u NQ_MAX_BLOCKS -u NQ_BLOCK \
    timeout --signal=TERM --kill-after=60s "$to" "./$PY_BIN" -g "$n" "$n" $flag > "$LOGDIR/cell_${tag}.stdout" 2>&1; local rc=$?
  kill "$clkpid" 2>/dev/null; wait "$clkpid" 2>/dev/null || true
  [[ -f "$dlog" ]] && tail -n +"$((before+1))" "$dlog" > "$LOGDIR/cell_${tag}_dispatch.log"
  tr -d '\r' < "$LOGDIR/cell_${tag}.stdout" | grep -E '^ *[0-9]+:' | sed 's/^/      /'
  if [[ "$rc" != "0" || ! -f "$src" ]]; then fail "${tag}_run" "rc=$rc ($(tail -1 "$LOGDIR/cell_${tag}.stdout" | tr -d '\r' | cut -c1-120)) $(grep -o '\[crunner-input-missing\][^-]*' "$LOGDIR/cell_${tag}_dispatch.log" 2>/dev/null | head -1)"; return 1; fi
  cp "$src" "$LG"; cp -f "/tmp/crunner_N${n}_results.bin" "$LOGDIR/bins/${tag}_results.bin" 2>/dev/null || true
  local KMS TOT REC SHA ok=1
  KMS="$(grep -o 'kernel_ms=[0-9.]*' "$LG" | head -1 | cut -d= -f2)"; TOT="$(grep -o 'total_sum=[0-9]*' "$LG" | head -1 | cut -d= -f2)"; REC="$(grep -o 'records=[0-9]*' "$LG" | head -1 | cut -d= -f2)"
  SHA="$(sha256sum "$LOGDIR/bins/${tag}_results.bin" 2>/dev/null | cut -c1-16)"
  C_IN="$(grep "\[crunner-dispatch\] N=${n} " "$LOGDIR/cell_${tag}_dispatch.log" 2>/dev/null | grep -o 'constellations_N[^ ]*sched394f.bin' | head -1)"
  local want_in="constellations_N${n}_"; [[ -n "$flag" ]] && want_in="constellations_N${n}_${flag#-pq}.bin.soa_ref_361.bin."
  [[ "$C_IN" == ${want_in}* ]] && pass "${tag}_dispatch_names_the_input ($C_IN)" || { fail "${tag}_dispatch_input" "${C_IN:-none}, expected ${want_in}*"; ok=0; }
  grep "N=${n} .*NQ_LOGIC=qmrv" "$LOGDIR/cell_${tag}_dispatch.log" 2>/dev/null | grep "NQ_BLOCK=${BK} " | grep -q "NQ_MAX_BLOCKS=${MB} " && grep -q 'qmrv_poploop=2 qmrv_cover=1' "$LG" && grep -q 'qmrv_order=1 qmrv_order_c=8' "$LG" && grep -q "\[gpu-config\] BLOCK=${BK} MAX_BLOCKS=${MB} " "$LG" \
    && pass "${tag}_qmrv_p2_order1_c8_at_${BK}x${MB}" || { fail "${tag}_config" "$(grep -o '\[gpu-config\].*' "$LG" | head -1)"; ok=0; }
  if [[ -n "$flag" ]]; then [[ "$REC" == "${EXPREC[$n,$flag]}" ]] && pass "${tag}_records_${REC} (every record the generator makes with ${flag#-pq} preset queens)" || { fail "${tag}_records" "records=${REC:-?}, expected ${EXPREC[$n,$flag]} -- the filter dropped or the generator made something else"; ok=0; }
  else [[ "$SHA" == "${BINSHA[$n]}" ]] && pass "${tag}_per_thread_results_sha_${SHA:0:8} (production's)" || { fail "${tag}_results_sha" "sha ${SHA:-?} != ${BINSHA[$n]}"; ok=0; }; fi
  grep -q "claims=$(( ${REC:-0} + THREADS )) " "$LG" && pass "${tag}_queue_drained (claims = records + $THREADS)" || { fail "${tag}_claims" "$(grep -o '\[gpu-queue\] claims.*' "$LG" | head -1)"; ok=0; }
  if grep -q '\[gpu-run-correctness\] MATCH' "$LG" && [[ "$TOT" == "${ORACLE[$n]}" ]]; then pass "${tag}_oracle_MATCH total_sum=$TOT"; else fail "${tag}_oracle" "total_sum=${TOT:-?} expected ${ORACLE[$n]}"; ok=0; fi
  local pw lo mhz secs; read -r pw lo mhz secs <<< "$(power_of "$LOGDIR/clk_${tag}.tsv")"
  info "${tag}" "N=$n ${flag:-(production presets)} records=$REC kernel_ms=$KMS ($(hms "$KMS")) | $secs s under load, mean $pw W, SM $mhz MHz"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$tag" "$n" "${flag:--}" "$C_IN" "${REC:-?}" "${KMS:-?}" "${TOT:-?}" "${5:-?}" "$(ratio "${KMS:-0}" "${5:-0}")" "${SHA:-?}" "$start" >> "$TSV"
  [[ "$ok" == "1" ]] && C_MS="$KMS"; [[ "$ok" == "1" ]]
}
banner "A21: ./$PY_BIN -g 21 21 (production as it is)"
tcell A21 21 "" 20m "${PROD[21]}" || summary_exit
A21="$C_MS"; RA="$(ratio "$A21" "${PROD[21]}")"
if band "$RA" 0.97 1.03; then pass "A21_within_3pct_of_436 ($RA x ${PROD[21]} ms)"; else fail "A21_not_within_3pct_of_436" "$RA: the machine is not in its usual state"; fi
ADOPT=1
banner "T21: ./$PY_BIN -g 21 21 -pq5 (builds the 5-queen input, then runs it)"
if tcell T21 21 "-pq5" 40m "$A21"; then T21="$C_MS"; IN21="$C_IN"; r21="$(ratio "$T21" "$A21")"
  if band "$r21" 0.87 0.95; then pass "P1_T21_over_A21_in_0.87_0.95 ($r21; trips per solution on Claude's samples 0.909)"; elif band "$r21" 1.00 99; then fail "P1_REFUTED_T21_over_A21" "$r21 >= 1.00 (stated 0.87 .. 0.95)"; else info "P1_outside_statement" "T21 / A21 = $r21, stated 0.87 .. 0.95"; fi
  band "$r21" 0 0.97 || ADOPT=0
else ADOPT=0; fi
banner "T22: ./$PY_BIN -g 22 22 -pq6 (builds the 6-queen input, then runs it)"
if tcell T22 22 "-pq6" 90m "${PROD[22]}"; then T22="$C_MS"; IN22="$C_IN"; r22="$(ratio "$T22" "${PROD[22]}")"
  if band "$r22" 0.87 0.95; then pass "P2_T22_over_436_G22_in_0.87_0.95 ($r22; trips per solution on Claude's samples 0.913)"; elif band "$r22" 1.00 99; then fail "P2_REFUTED_T22_over_G22" "$r22 >= 1.00 (stated 0.87 .. 0.95)"; else info "P2_outside_statement" "T22 / 436's G22 = $r22, stated 0.87 .. 0.95"; fi
  band "$r22" 0 0.97 || ADOPT=0
else ADOPT=0; fi

# ---------------------------------------------------------------------
# 5. CPU, after the cells: the new inputs (rowscan, census per record == queue, trips per solution)
# ---------------------------------------------------------------------
banner "CPU: the new inputs against the production ones (samples)"
declare -A NEWIN=([21]="${IN21:-}" [22]="${IN22:-}") EVN=([21]="${EVN21:-500}" [22]="${EVN22:-12000}") EVP=([21]="${EVP21:-2000}" [22]="${EVP22:-28000}")
smp() { python3 - "$1" "$2" "$3" <<'PYEOF'
import sys, os
src, dst, every = sys.argv[1], sys.argv[2], int(sys.argv[3])
m = os.path.getsize(src) // 28
with open(src, 'rb') as f, open(dst, 'wb') as g:
    for i in range(every // 2, m, every):
        f.seek(i * 28); g.write(f.read(28))
PYEOF
}
for n in 21 22; do
  [[ -n "${NEWIN[$n]}" && -s "${NEWIN[$n]}" ]] || { info "census[N=$n]" "skipped (no new input)"; continue; }
  rowscan "N${n}_new" "$n" "${NEWIN[$n]}" || true
  smp "${NEWIN[$n]}" "$LOGDIR/cpu/new_N$n.bin" "${EVN[$n]}"; smp "${INP[$n]}" "$LOGDIR/cpu/prod_N$n.bin" "${EVP[$n]}"
  for k in new prod; do
    ( NQ_LOGIC=queue "./$CPU_BIN" "$n" "$LOGDIR/cpu/${k}_N$n.bin" "$LOGDIR/cpu/queue_${k}_N$n.bin" > "$LOGDIR/cpu/queue_${k}_N$n.log" 2>&1 ) &
    ( NQ_LOGIC=census "./$CPU_BIN" "$n" "$LOGDIR/cpu/${k}_N$n.bin" "$LOGDIR/cpu/census_${k}_N$n.bin" > "$LOGDIR/cpu/census_${k}_N$n.log" 2>&1 ) &
  done
done
wait
for n in 21 22; do
  [[ -s "$LOGDIR/cpu/census_new_N$n.log" ]] || continue
  for k in new prod; do
    if [[ -s "$LOGDIR/cpu/queue_${k}_N$n.bin" ]] && cmp -s "$LOGDIR/cpu/queue_${k}_N$n.bin" "$LOGDIR/cpu/census_${k}_N$n.bin"; then pass "Y_${k}_N${n}_census_equals_queue_per_record ($(nrec "$LOGDIR/cpu/${k}_N$n.bin") records)"
    else fail "Y_${k}_N${n}_per_record" "the qmrv census differs from the queue search on the $k sample of N=$n"; fi
  done
  python3 - "$LOGDIR/cpu/census_new_N$n.log" "$LOGDIR/cpu/census_prod_N$n.log" "$n" <<'PYEOF' | tee -a "$LOGDIR/cpu/trips_per_solution.txt"
import sys, re
def rd(p):
    t = {}
    for l in open(p):
        if l.startswith('[census]'): t.update(re.findall(r'(\w+)=(-?\d+)', l))
        if l.startswith('[kernel-cputest-done]'): t['sum'] = re.search(r'total_sum=(\d+)', l).group(1)
    return t
a, b = rd(sys.argv[1]), rd(sys.argv[2])
ta, tb = int(a['trips']) / int(a['sum']), int(b['trips']) / int(b['sum'])
print("INFO  trips_per_solution[N=%s]: new %.4f (%s records, %.1f%% of the scans in solution-free subtrees), production %.4f (%s records, %.1f%%): ratio %.4f" % (
    sys.argv[3], ta, a['records'], 100.0 * int(a['barren_scans']) / int(a['scans']), tb, b['records'], 100.0 * int(b['barren_scans']) / int(b['scans']), ta / tb))
PYEOF
done
[[ "$HARDFAIL" -ne 0 ]] && ADOPT=0
if [[ "$ADOPT" == "1" ]]; then info "ADOPTION_RULE_MET" "one preset queen fewer: N=21 ${r21:-?} x A21, N=22 ${r22:-?} x 436's G22 -> 438 makes 5 / 6 / 6 preset queens the default at N=21 / 22 / 23 and runs -g 21 23"
else info "ADOPTION_RULE_NOT_MET" "436 stays production as it is"; fi
banner "Results"; python3 - "$TSV" <<'PYEOF' | tee "$LOGDIR/9_cells.txt"
import sys
rows=[l.rstrip('\n').split('\t') for l in open(sys.argv[1])]
w=[max(len(r[i]) for r in rows if i<len(r)) for i in range(len(rows[0]))]
for r in rows: print('  '.join(c.ljust(w[i]) for i,c in enumerate(r)))
PYEOF
echo "results: $TSV"
summary_exit
