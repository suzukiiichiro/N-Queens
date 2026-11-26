#!/usr/bin/env bash
# 428_validate.sh -- PRODUCTION SWITCH: ./428Py_kernel_maxd16_final -g runs the flat mrv search on the shared queue
# (NQ_LOGIC=qmrv in the table's env prefix). The kernel source is 427's with QMRV_FORCED defaulting to 0 (= 427's variant
# k8f0); this harness gates the switch on the real -g path.
#
# WHERE 427 ENDED (2026-11-26, OK=83 FAIL=0): k8f0 at MAX_BLOCKS 960: N=21 60,866.2 ms (0.699 x the queue anchor), N=22 516,259.4 ms
#   (0.679 x 426's G22), N=25 slice B 1,306,407.3 ms (0.589 x 425's DQ960); oracle / totals / per-record equality everywhere.
#
#   S0 static: .py notes, tags, table entry with NQ_LOGIC=qmrv, 3/3 vs 427Py (when found); .cu kernel region sha == 419's, code region
#      1/1 vs 427's .cu (when found), QMRV_FORCED default 0; THIS DIRECTORY holds rev386_validation_helpers.py and the N=NMIN..NMAX
#      CRunner inputs (the -g path would otherwise start building inputs here)                                               HARD
#   S1 ptxas: five instantiations as 419, queue 192 B, qmrv 112 B, spill 0                                                    HARD
#   S2-S8 SASS of the 426 kernels == recorded; S9 kernel_qmrv_gpu == 427's k8f0 binary (sha 49c2399d, 652 instructions)       HARD
#   RS rowscan (CPU): every record of the N=NMIN..NMAX inputs (N=23 for the first time), and of the N=24 / N=25 inputs when found HARD
#   Y2 CPU: qmrv (this default build) == queue on the first 64 records of slice C (when the slice is found)                   HARD
#   CB codon build of 428Py                                                                                                   HARD
#   G  ./428Py_kernel_maxd16_final -g NMIN NMAX (default 21 23; about 1 h 35: N=21 61 s, N=22 8.6 min, N=23 ~80 min)
#      per N: logic=qmrv, dispatch.log names NQ_LOGIC=qmrv, 32 x 960, claims = records + 30,720, oracle MATCH,
#      /tmp/crunner_N<N>_results.bin sha 1bfab090 / 9a6ca49e / d905b177 (the per-thread sums of the as-built kernel)          HARD
#   SIDE (not part of the adoption; correctness HARD): M22_1280 = N=22 direct at MAX_BLOCKS 1280; DM1280 = slice B at 1280
#   PRE-REGISTERED (fixed 2026-11-26): G21 within +-3 % of 427's V_k8f0 (60,866.2 ms); G22 within +-3 % of 427's M22 (516,259.4 ms);
#      G23 / 426's production value (6,993,309 ms) in 0.60 .. 0.72. Refuted: G23 >= 0.80.
#      1280: M22_1280 / G22 <= 0.97 and DM1280 / 427's DM (1,306,407.3 ms) <= 0.97 (N=21 gave 0.889). Refuted: >= 1.00.
#   ADOPTION: every HARD -> 428 is the production .py / binary; production values for N=21..NMAX become this run's.
#      N=24 / N=25 keep their 415-r3 / 419-r3 values (as-built search) until they are next run.
#      Both 1280 cells <= 0.97 -> 429 raises MAX_BLOCKS to 1280 for qmrv (checked on -g).
#
# USAGE -- in the PRODUCTION directory (the one with the constellations_N2x_* inputs and rev386_validation_helpers.py):
#   STATIC_ONLY=1 bash 428_validate.sh
#   bash 428_validate.sh 2>&1 | tee 428_validate_stdout.log          (inside screen; detach with Ctrl+A then D -- NOT Ctrl+Z)
#   about 2 h 10 with the side cells. NMAX=22: about 45 min. SIDE=0 skips the 1280 cells. SKIP_BUILD=1. TIMEOUT_DURATION=6h.

set -u
REV="428"
SKIP_BUILD="${SKIP_BUILD:-0}"; STATIC_ONLY="${STATIC_ONLY:-0}"; NMIN="${NMIN:-21}"; NMAX="${NMAX:-23}"; TIMEOUT_DURATION="${TIMEOUT_DURATION:-6h}"; SIDE="${SIDE:-1}"
SEARCH_ROOT="${SEARCH_ROOT:-$HOME}"
PY_SRC="${PY_SRC:-428Py_kernel_maxd16_final.py}"; PY_BIN="${PY_BIN:-${PY_SRC%.py}}"
PREV_PY="${PREV_PY:-427Py_kernel_maxd16_final.py}"; PREV_CU="${PREV_CU:-427_kernel_maxd16.cu}"
CU_SRC="${CU_SRC:-428_kernel_maxd16.cu}"; CU_BIN="${CU_BIN:-428_kernel_maxd16}"; CPU_BIN="${CPU_BIN:-428_cpu}"
CRLOG="${CRLOG:-428_crunner_logs}"
KERNEL_SHA_419="3b67e26c23bf3454"; QMRV_SHA_427="${QMRV_SHA_427:-49c2399d55c0f066}"; QMRV_REAL_427="${QMRV_REAL_427:-652}"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"; CUOBJDUMP="${CUOBJDUMP:-/usr/local/cuda/bin/cuobjdump}"; CODON="${CODON:-codon}"; ARCH="${ARCH:-sm_86}"; GCC="${GCC:-gcc}"
CLK_INTERVAL="${CLK_INTERVAL:-5}"; THREADS="${THREADS:-30720}"; SASS_CHECK="${SASS_CHECK:-1}"; NSL="${NSL:-25}"
declare -A ORACLE=([21]="${ORACLE21:-314666222712}" [22]="${ORACLE22:-2691008701644}" [23]="${ORACLE23:-24233937684440}" [24]=227514171973736 [25]=2207893435808352)
declare -A PROD=([21]=86902.344 [22]=760723.5 [23]=6993309 [24]=73112528 [25]=728149056)          # 426 (queue) for 21..23; as-built for 24 / 25
declare -A BINSHA=([21]="${BINSHA21:-1bfab0900918dd44}" [22]="${BINSHA22:-9a6ca49e165bde40}" [23]="${BINSHA23:-d905b1773dc4bceb}")
declare -A STREAM=([21]="constellations_N21_6.bin" [22]="constellations_N22_7.bin" [23]="constellations_N23_7.bin" [24]="constellations_N24_7.bin" [25]="constellations_N25_7.bin")
V21_MS="${V21_MS:-60866.172}"; M22_MS="${M22_MS:-516259.438}"; DM427_MS="${DM427_MS:-1306407.25}"; B_TOTAL="${B_TOTAL:-6910807391840}"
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
if [[ -s rev386_validation_helpers.py ]]; then pass "helper_module_here[rev386_validation_helpers.py]"; else fail "helper_module_here" "rev386_validation_helpers.py is not in this directory (found in: $(where rev386_validation_helpers.py)) -- run 428 in the production directory: copy $PY_SRC, $CU_SRC and this script there"; fi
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
NOTE_LINES=$(awk '/^# =+$/{f=1} f&&/^#/{n++} END{print n+0}' "$PY_SRC")
{ grep -q "^# ${REV} " "$PY_SRC" && [[ "$NOTE_LINES" -ge 20 ]]; } && pass "py_revision_notes_present ($NOTE_LINES comment lines)" || fail "py_revision_notes_present" "no '# ${REV} ...' note block (rule 8)"
grep -qE "^REV_TAG:str=\"${REV}\"" "$CODE" && pass "source_rev_tag_is_${REV}" || fail "source_rev_tag_is_${REV}" "wrong REV_TAG"
grep -qF "CRunnerEntry(17,\"./${CU_BIN}\",\"NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 \"" "$CODE" && pass "source_table_entry_maxd17_${REV}_binary_NQ_LOGIC_qmrv_helper_prefix" || fail "source_table_entry" "table entry wrong"
grep -qE "^A10G_FINAL_DEFAULT_MAX_BLOCKS:int=960\b" "$CODE" && pass "source_default_max_blocks_is_960" || fail "source_default_max_blocks_is_960" "default not 960"
[[ -f "$PREV_PY" ]] || PREV_PY="$(find "$SEARCH_ROOT" -name 427Py_kernel_maxd16_final.py 2>/dev/null | head -1)"
if [[ -n "$PREV_PY" && -f "$PREV_PY" ]]; then
  py_code_region "$PREV_PY" > "/tmp/${REV}_prev_code.py"
  PR_=$(diff "/tmp/${REV}_prev_code.py" "$CODE" | grep -c '^<' || true); PA_=$(diff "/tmp/${REV}_prev_code.py" "$CODE" | grep -c '^>' || true)
  [[ "$PR_" == "3" && "$PA_" == "3" ]] && pass "py_diff_fingerprint_vs_427Py (removed=3 added=3 EXECUTABLE lines; $PREV_PY)" || fail "py_diff_fingerprint_vs_427Py" "removed=$PR_ added=$PA_, expected 3/3"
else info "py_diff_fingerprint_vs_427Py" "skipped (427Py not found)"; fi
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
[[ -f "$PREV_CU" ]] || PREV_CU="$(find "$SEARCH_ROOT" -name 427_kernel_maxd16.cu 2>/dev/null | head -1)"
if [[ -n "$PREV_CU" && -f "$PREV_CU" ]]; then
  cu_code_region "$PREV_CU" > "/tmp/${REV}_prev_code.cu"
  CR_=$(diff "/tmp/${REV}_prev_code.cu" "/tmp/${REV}_cur_code.cu" | grep -c '^<' || true); CA_=$(diff "/tmp/${REV}_prev_code.cu" "/tmp/${REV}_cur_code.cu" | grep -c '^>' || true)
  [[ "$CR_" == "1" && "$CA_" == "1" ]] && pass "cu_diff_fingerprint_vs_427 (removed=1 added=1 code line: the QMRV_FORCED default; $PREV_CU)" || fail "cu_diff_fingerprint_vs_427" "removed=$CR_ added=$CA_, expected 1/1"
else info "cu_diff_fingerprint_vs_427" "skipped (427 .cu not found)"; fi
grep -qE '^#define QMRV_FORCED 0\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_K 8\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_CKPT 0\b' "/tmp/${REV}_cur_code.cu" && grep -qE '^#define QMRV_POPLOOP 1\b' "/tmp/${REV}_cur_code.cu" && pass "cu_qmrv_defaults_are_k8f0 (K 8, FORCED 0, CKPT 0, POPLOOP 1)" || fail "cu_qmrv_defaults" "the defaults are not 427's k8f0"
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
  [[ "$FR" == "112" && "$SP" == "0 bytes spill stores, 0 bytes spill loads" ]] && pass "S1_ptxas_qmrv_frame112_spill0_regs${RG} (427 k8f0: 112 / 47)" || { fail "S1_ptxas_qmrv" "frame=${FR:-?}B regs=${RG:-?} ${SP:-no ptxas line}"; summary_exit; }
fi
"$CUOBJDUMP" -sass "./$CU_BIN" > "$LOGDIR/sass/${CU_BIN}.txt" 2>&1
if [[ "$SASS_CHECK" == "1" ]]; then
for trip in "kernel_dfs_iter_gpu_maxd16ILi402E:821302f227dcd160:446:S2_402" "kernel_dfs_iter_gpu_maxd16ILi403E:e940cb96e5e65fc4:445:S3_403" "kernel_dfs_iter_gpu_maxd16ILi423E:c8316e183df391d7:447:S4_423" "kernel_dfs_iter_gpu_maxd16ILi424E:f60ecee7eab9450b:447:S5_424" "kernel_dfs_iter_gpu_maxd16ILi425E:4e3b9e8f0366db1a:454:S6_425" "kernel_queue_gpu:66d7b91957692186:355:S8_queue"; do IFS=: read -r fn want wreal tag <<< "$trip"
  read -r N_SHA N_REAL N_LOOP N_TOT <<< "$(sass_stat "$LOGDIR/sass/${CU_BIN}.txt" "$fn" LDL.64)"
  [[ "$N_SHA" == "$want" && "$N_REAL" == "$wreal" ]] && pass "${tag}_sass_is_426s (sha $N_SHA, real $N_REAL)" || { fail "${tag}_sass_differs_from_426" "sha $N_SHA real $N_REAL, recorded $want / $wreal: stop"; summary_exit; }
done
read -r N_SHA N_REAL N_LOOP N_TOT <<< "$(sass_stat "$LOGDIR/sass/${CU_BIN}.txt" "kernel_qmrv_gpu" LDL)"
[[ "$N_SHA" == "$QMRV_SHA_427" && "$N_REAL" == "$QMRV_REAL_427" ]] && pass "S9_qmrv_sass_is_427s_k8f0 (sha $N_SHA, real $N_REAL: the kernel 427 measured)" || { fail "S9_qmrv_sass_differs_from_427_k8f0" "sha $N_SHA real $N_REAL, recorded $QMRV_SHA_427 / $QMRV_REAL_427 -- not the kernel 427 validated: stop"; summary_exit; }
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
  printf 'G%s\t%s\t%s\t960\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$n" "$n" "${LOGV:-?}" "${REC:-?}" "${KMS:-?}" "${TOT:-?}" "${PROD[$n]}" "$R" "${SHA:-?}" "$START" >> "$TSV"
  [[ "${LOGV:-}" == "qmrv" ]] && pass "G${n}_logic_is_qmrv" || fail "G${n}_logic" "logic=${LOGV:-?} -- the -g path did not select the qmrv search"
  grep -q 'qmrv_k=8 qmrv_forced=0 qmrv_ckpt=0 qmrv_poploop=1' "$LG" && pass "G${n}_variant_is_k8f0" || fail "G${n}_variant" "$(grep -o 'qmrv_k=.*' "$LG" | head -1)"
  grep -q "N=${n} .*NQ_LOGIC=qmrv" "$LOGDIR/3_G_dispatch.log" 2>/dev/null && pass "G${n}_dispatch_names_NQ_LOGIC_qmrv" || fail "G${n}_dispatch" "$(grep "N=${n} " "$LOGDIR/3_G_dispatch.log" 2>/dev/null | head -1 | cut -c1-200)"
  grep -q '\[gpu-config\] BLOCK=32 MAX_BLOCKS=960' "$LG" && grep -q 'helpers=1' "$LG" && pass "G${n}_config_32x960_helper1" || fail "G${n}_config" "$(grep -o '\[gpu-config\].*' "$LG" | head -1)"
  grep -q "claims=$(( ${REC:-0} + THREADS )) " "$LG" && pass "G${n}_queue_drained (claims = records + $THREADS)" || fail "G${n}_claims" "$(grep -o '\[gpu-queue\] claims.*' "$LG" | head -1)"
  if grep -q '\[gpu-run-correctness\] MATCH' "$LG" && [[ "$TOT" == "${ORACLE[$n]}" ]]; then pass "G${n}_oracle_MATCH total_sum=$TOT"; else fail "G${n}_oracle" "total_sum=${TOT:-?} expected ${ORACLE[$n]}"; fi
  if [[ -n "${BINSHA[$n]:-}" ]]; then [[ "$SHA" == "${BINSHA[$n]}" ]] && pass "G${n}_per_thread_results_sha_${SHA:0:8} (the same 30,720 sums as the as-built kernel)" || fail "G${n}_per_thread_results" "sha ${SHA:-?} != ${BINSHA[$n]}"; else info "G${n}_results_sha" "${SHA:-?} (no earlier per-thread reference at N=$n: this becomes it)"; fi
  info "G${n}_PRODUCTION_VALUE" "N=$n kernel_ms=$KMS ($(hms "$KMS")) = $R x the previous production value ${PROD[$n]} ms"
done
[[ -n "${GMS[21]:-}" ]] && { r="$(ratio "${GMS[21]}" "$V21_MS")"; band "$r" 0.97 1.03 && pass "P_G21_within_3pct_of_427_V_k8f0 ($r)" || info "P_G21_outside_statement" "G21 / 427's V_k8f0 = $r"; }
[[ -n "${GMS[22]:-}" ]] && { r="$(ratio "${GMS[22]}" "$M22_MS")"; band "$r" 0.97 1.03 && pass "P_G22_within_3pct_of_427_M22 ($r)" || info "P_G22_outside_statement" "G22 / 427's M22 = $r"; }
[[ -n "${GMS[23]:-}" ]] && { r="$(ratio "${GMS[23]}" "${PROD[23]}")"; if band "$r" 0.80 9; then fail "P_G23_REFUTED" "G23 / 426's production value = $r >= 0.80"; elif band "$r" 0.60 0.72; then pass "P_G23_over_426_in_0.60_0.72 ($r)"; else info "P_G23_outside_statement" "G23 / 426's production value = $r, stated 0.60 .. 0.72"; fi; }
read -r pw lo mhz secs <<< "$(power_of "$LOGDIR/clk_G.tsv")"; info "power[G]" "$secs s under load: mean $pw W, $lo s below 200 W, SM clock mean $mhz MHz"
echo "----- the -g table -----"; tr -d '\r' < "$LOGDIR/3_G.stdout" | grep -vE '^Script (started|done)'
G_HARD="$HARDFAIL"
if [[ "$HARDFAIL" -eq 0 ]]; then info "ADOPTION" "428 is the production .py / binary: -g runs the flat mrv search on the queue. Production values N=${NMIN}..${NMAX} are the G lines above; N above $NMAX keep their earlier values until next run"; else info "ADOPTION" "NOT adopted -- see FAIL lines (426Py / 426 binary remain production)"; fi

# ---------------------------------------------------------------------
# 5. SIDE: MAX_BLOCKS 1280 (does not enter the adoption)
# ---------------------------------------------------------------------
run_cell() { # TAG N INPUT EXPECT MB TIMEOUT  (direct run, NQ_LOGIC=qmrv)
  local tag="$1" n="$2" in="$3" exp="$4" mb="$5" to="$6" lg="$LOGDIR/cell_$1.log" out="$LOGDIR/bins/$1_results.bin"
  C_MS=""
  local apps; apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr -d ' ')"
  if [[ -n "$apps" ]]; then fail "${tag}_gpu_empty_before" "compute process(es) present: $apps"; return 1; fi
  echo "time,sm_mhz,mem_mhz,power_w,temp_c,util_pct" > "$LOGDIR/clk_${tag}.tsv"
  ( while true; do nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader,nounits 2>/dev/null; sleep "$CLK_INTERVAL"; done ) >> "$LOGDIR/clk_${tag}.tsv" 2>/dev/null &
  local clkpid=$! start; start="$(date -Is)"
  env -u NQ_PAD_MB -u NQ_CARVEOUT -u NQ_EXTRA_CTX -u NQ_LAYOUT -u NQ_BLOCK -u NQ_REC_OUT NQ_MAX_BLOCKS="$mb" NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 \
    timeout --signal=TERM --kill-after=60s "$to" "./$CU_BIN" "$n" "$in" "$out" "$exp" > "$lg" 2>&1; local rc=$?
  kill "$clkpid" 2>/dev/null; wait "$clkpid" 2>/dev/null || true
  local kms tot recs pw lo mhz secs
  kms="$(grep -o 'kernel_ms=[0-9.]*' "$lg" | head -1 | cut -d= -f2)"; tot="$(grep -o 'total_sum=[0-9]*' "$lg" | head -1 | cut -d= -f2)"; recs="$(grep -o 'records=[0-9]*' "$lg" | head -1 | cut -d= -f2)"
  read -r pw lo mhz secs <<< "$(power_of "$LOGDIR/clk_${tag}.tsv")"
  printf '%s\t%s\tqmrv\t%s\t%s\t%s\t%s\t-\t-\t%s\t%s\n' "$tag" "$n" "$mb" "${recs:-?}" "${kms:-?}" "${tot:-?}" "$(sha256sum "$out" 2>/dev/null | cut -c1-16)" "$start" >> "$TSV"
  rm -f "$out"
  if [[ "$rc" == "0" && -n "$kms" && "$tot" == "$exp" ]] && grep -q '\[gpu-run-correctness\] MATCH' "$lg" && grep -q "\[gpu-config\] BLOCK=32 MAX_BLOCKS=${mb} " "$lg" && grep -q "claims=$(( ${recs:-0} + 32 * mb )) " "$lg"; then
    pass "${tag} [qmrv, N=$n, MAX_BLOCKS $mb] kernel_ms=$kms ($(hms "$kms")) total_sum=$tot MATCH | ${pw} W mean, ${lo} s below 200 W, SM ${mhz} MHz"; C_MS="$kms"
  else fail "${tag}" "rc=$rc total_sum=${tot:-?} expected $exp ($(tail -1 "$lg" | cut -c1-160))"; return 1; fi
}
if [[ "$SIDE" == "1" && "$G_HARD" -eq 0 ]]; then
  banner "SIDE: MAX_BLOCKS 1280 (direct runs; not part of the adoption)"
  R22S=""; RBS=""
  if [[ "$NMIN" -le 22 && "$NMAX" -ge 22 && -n "${GMS[22]:-}" ]]; then
    run_cell M22_1280 22 "${INP[22]}" "${ORACLE[22]}" 1280 50m && { R22S="$(ratio "$C_MS" "${GMS[22]}")"; info "M22_1280 / G22" "$R22S (stated <= 0.97; refuted >= 1.00)"; }
  fi
  if [[ -n "$SLB" && -s "$SLB" ]]; then
    run_cell DM1280 "$NSL" "$SLB" "$B_TOTAL" 1280 150m && { RBS="$(ratio "$C_MS" "$DM427_MS")"; info "DM1280 / 427's DM ($DM427_MS ms at 960)" "$RBS (stated <= 0.97; refuted >= 1.00)"; }
  else info "DM1280" "skipped (slice B not found)"; fi
  if [[ -n "$R22S" && -n "$RBS" ]]; then
    if band "$R22S" 0 0.97 && band "$RBS" 0 0.97; then pass "P_1280_both_le_0.97 (N=22 $R22S, slice B $RBS): 429 can raise MAX_BLOCKS to 1280 for qmrv"
    elif band "$R22S" 1.00 9 || band "$RBS" 1.00 9; then fail "P_1280_REFUTED" "N=22 $R22S, slice B $RBS: 1280 is not faster everywhere -- MAX_BLOCKS stays 960"
    else info "P_1280_outside_statement" "N=22 $R22S, slice B $RBS"; fi
  fi
fi
banner "Results"; python3 - "$TSV" <<'PYEOF' | tee "$LOGDIR/9_cells.txt"
import sys
rows=[l.rstrip('\n').split('\t') for l in open(sys.argv[1])]
w=[max(len(r[i]) for r in rows if i<len(r)) for i in range(len(rows[0]))]
for r in rows: print('  '.join(c.ljust(w[i]) for i,c in enumerate(r)))
PYEOF
echo "results: $TSV"
summary_exit
