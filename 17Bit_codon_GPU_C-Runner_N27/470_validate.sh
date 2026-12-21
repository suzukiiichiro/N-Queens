#!/usr/bin/env bash
# 470_validate.sh -- N = 27 support. One source, three binaries: ./470_kernel_maxd16 (the default build = 468's kernel, N <= 25),
#   ./470_kernel_n26 (-DQMRV_N26=1 = 469's N = 26 kernel: 19 row slots, 104 B) and ./470_kernel_n27 (-DQMRV_N27=1: 20 row slots,
#   N <= 27, a 112 B block). What is checked:
#   static -> nvcc default (S9: == 468's SASS, 96 B) -> nvcc N26 (S11: == 469's SASS, 104 B) -> nvcc N27 (S12: the SASS counted off the
#   machine, 616 instructions, 112 B, 48 registers) -> gcc, codon ->
#   R27 (CPU, no input needed): 28 N = 27 records made by plain Python from the .py's own functions -- 4 with 20 rows (the function
#       ids 0, 12, 19, 23) and 2 from each of 12 of the 126 start constellations that get more preset queens (17 .. 19 rows) --
#       counted three ways: 470_plain_count.c (the preset recursion carried to the last row), 470_ref_dfs.c (a port of the .py's
#       dfs_iter) and the N27 build of the kernel: the same count for every record, and the counts made off the machine.
#       P5: the kernel refuses a record of the functions 8 .. 11. The default and the N26 build refuse N = 27 ->
#   G   ./470Py_kernel_maxd16_final -g 21 22 (the default binary through the .py) ->
#   T (CPU: the N27 build == the default a record and in every counter, samples of N=21 .. 25; == the N26 build on a sample of N=26
#       when its input is here), RS (rowscan), SS (470_sched_sort.py == 394f's sched file, byte for byte) ->
#   K27 (GPU: ./470_kernel_n27 on 25 of the R27 records == the reference, a record; about 15 minutes: one thread a record, and the
#       one 20-row record among them is 1.8e9 trips) -> two warm-ups, the N=21 cells D N N D (N = the N27 binary: what the 112 B
#       block costs) -> C22 (470_run27.sh: N=22 in 4 chunks on every GPU with the N27 binary: the oracle and the single run's results.bin).
#   HARD: everything but the readings of time. REGISTERED: N / D in the N=21 cells 0.99 .. 1.02 (104 B read 1.0002). Outside: INFO.
#   LINE (set before the run): all HARD and N / D <= 1.03 -> N = 27 runs with ./470_kernel_n27 as it is.
#   If a GPU is in use, the script stops before the GPU steps without a failure.
#
# Run:  bash 470_validate.sh 2>&1 | tee 470_validate_stdout.log
#       (8 vCPU, NQ_CRunner: about 60 minutes -- builds 3, R27 about 15, -g 21 22 4, T 8, K27 15, the cells and C22 7.  GPU=0 stops before the GPU.
#        R27_BIG=0 leaves the four 20-row records out of R27 and K27: a quick pass of the script, not the validation.)
set -u
REV=470
CU_SRC="${REV}_kernel_maxd16.cu"; PY_SRC="${REV}Py_kernel_maxd16_final.py"; CU_BIN="${REV}_kernel_maxd16"; N26_BIN="${REV}_kernel_n26"; N27_BIN="${REV}_kernel_n27"; PY_BIN="${REV}Py_kernel_maxd16_final"
REF_SRC="${REV}_ref_dfs.c"; PLAIN_SRC="${REV}_plain_count.c"; GENS="${REV}_gen_sample.py"; SORTER="${REV}_sched_sort.py"; RUNNER="${REV}_run27.sh"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"; CUOBJDUMP="${CUOBJDUMP:-/usr/local/cuda/bin/cuobjdump}"; CODON="${CODON:-codon}"; ARCH="${ARCH:-sm_86}"
GPU="${GPU:-1}"; SASS_CHECK="${SASS_CHECK:-1}"; R27_BIG="${R27_BIG:-1}"; CLK_INTERVAL="${CLK_INTERVAL:-2}"; CPU_TIMEOUT="${CPU_TIMEOUT:-60m}"; LINE="${LINE:-1.03}"
NCPU="$(nproc)"
N26_FLAGS="-DQMRV_N26=1"; N27_FLAGS="-DQMRV_N27=1"
QMRV_SHA_D=de5a076e63289e1c; QMRV_REAL_D=616; PP_SHA_D=b92451e82687d6c4          # 468's kernel
QMRV_SHA_S=e114f6f974d1d1f6; QMRV_REAL_S=616; PP_SHA_S=bd50cbe2c98b591a          # the N26 build = 469's
QMRV_SHA_N=a69a66194b3ddd41; QMRV_REAL_N=616; PP_SHA_N=577ffde0343a943c          # the N27 build, nvcc 13.0.88 off the machine
SHA_BIG=abd55645fae332b2; SHA_CURED=73ef86cc60a792ec       # the R27 records as plain Python made them off the machine
SHA_RES=18d717ac300163b8; SHA_RES_CURED=3498bf688b36eb77; SHA_RES_K=b109daf051cf47ba   # their counts made off the machine: all 28 (sum 7,066,769,144), the 24 alone, the K27 set
NSC27=38604
CURED_SC="17303 17304 15225 15231 17309 21398 13140 13157 15249 17324 19378 21415"   # 12 of the 126 start constellations of N = 27 with j <= 16: 10, 9 and 8 preset queens
declare -A IN=([21]="constellations_N21_6.bin.soa_ref_361.bin.maxd14only_363.bin.sched394f.bin" [22]="constellations_N22_7.bin.soa_ref_361.bin.maxd14only_363.bin.sched394f.bin" [23]="constellations_N23_7.bin.soa_ref_361.bin.maxd16only_413.bin.sched394f.bin" [24]="constellations_N24_7.bin.soa_ref_361.bin.d16only_415.bin.sched394f.bin" [25]="constellations_N25_7.bin.soa_ref_361.bin.d17only_417.bin.sched394f.bin" [26]="constellations_N26_7.bin.soa_ref_361.bin.d18only_469.bin.sched394f.bin")
declare -A ORACLE=([21]="${ORACLE21:-314666222712}" [22]="${ORACLE22:-2691008701644}")   # the env overrides are for trials of the script off the machine
declare -A PROD=([21]=20424.611 [22]=173459.422)                                  # 468's
declare -A BINSHA=([21]=aaee8e89 [22]=756cffdf)
declare -A EVERY=([21]=4000 [22]=60000 [23]=150000 [24]=400000 [25]=1500000 [26]=18000000)
declare -A TRIPS=([21]=252771554 [22]=151233425 [23]=515644350 [24]=1715433937 [25]=4579694816)     # 468's T step
PASS=0; FAIL=0; FAILED_CHECKS=()
TS="$(date +%Y%m%d_%H%M%S)"; LOGDIR="${LOGDIR:-${REV}_validate_${TS}}"; TSV="$LOGDIR/${REV}_results.tsv"
pass() { PASS=$((PASS+1)); echo "OK    $1"; }
fail() { FAIL=$((FAIL+1)); FAILED_CHECKS+=("$1"); echo "FAIL  $1: $2"; }
info() { echo "INFO  $1: $2"; }
banner() { echo; echo "======================================================"; echo "$*"; echo "======================================================"; }
ratio() { awk -v a="$1" -v b="$2" 'BEGIN{ if (b+0 == 0) print "nan"; else printf "%.4f", a/b }'; }
band() { awk -v x="$1" -v lo="$2" -v hi="$3" 'BEGIN{exit !(x>=lo && x<=hi)}'; }
le() { awk -v x="$1" -v y="$2" 'BEGIN{exit !(x+0<=y+0)}'; }
field() { grep -o "$2=[0-9.]*" "$1" 2>/dev/null | head -1 | cut -d= -f2; }
hms() { awk -v k="${1:-0}" 'BEGIN{printf "%d:%02d:%04.1f", int(k/3600000), int(k/60000)%60, (k/1000)%60}'; }
locate() { for d in . ../15Bit_codon_GPU_C-Runner; do [[ -s "$d/$1" ]] && { echo "$d/$1"; return; }; done; }
summary_exit() {
  [[ -n "${CLK_PID:-}" ]] && kill "$CLK_PID" 2>/dev/null
  if [[ -d "$LOGDIR" ]]; then
    { echo "=== $REV env (post) $(date -Is) ==="; nvidia-smi 2>&1; } > "$LOGDIR/99_env_post.txt" 2>&1
    sudo -n chown -R "$(id -u):$(id -g)" "$LOGDIR" 2>/dev/null || true
    rm -rf "$LOGDIR/bins" "$LOGDIR"/run22/bins "$LOGDIR"/run22/tmp 2>/dev/null
    TARBALL="${LOGDIR}.tar.gz"; tar czf "$TARBALL" "$LOGDIR" 2>/dev/null && echo "tarball: $TARBALL"
  fi
  echo; echo "===== ${REV} summary ====="; echo "OK=$PASS  FAIL=$FAIL"
  if [[ "$FAIL" -gt 0 ]]; then echo "FAILED CHECKS:"; for c in "${FAILED_CHECKS[@]}"; do echo "  - $c"; done; exit 1; fi
  exit 0
}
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
# deal <in> <parts> <prefix>: record i goes to part i % parts.   gather <out> <records> <parts> <prefix>: the results back in record order
deal() { python3 -c 'import sys
s = open(sys.argv[1], "rb").read(); p = int(sys.argv[2]); n = len(s) // 28
for j in range(p):
    open("%s%03d.bin" % (sys.argv[3], j), "wb").write(b"".join(s[28 * i:28 * i + 28] for i in range(j, n, p)))' "$@"; }
gather() { python3 -c 'import sys
n = int(sys.argv[2]); p = int(sys.argv[3]); out = [b""] * n
for j in range(p):
    try: r = open("%s%03d.out" % (sys.argv[4], j), "rb").read()
    except OSError: r = b""
    for t, i in enumerate(range(j, n, p)): out[i] = r[8 * t:8 * t + 8]
open(sys.argv[1], "wb").write(b"".join(out))' "$@"; }

banner "470: static   (line, set before the run: all HARD and N27 / default <= $LINE in the N=21 cells)"
for f in "$CU_SRC" "$PY_SRC" "$REF_SRC" "$PLAIN_SRC" "$GENS" "$SORTER" "$RUNNER" rev386_validation_helpers.py; do [[ -s "$f" ]] && pass "file_present[$f]" || { fail "file_present[$f]" "missing"; summary_exit; }; done
grep -q '^REV_TAG:str="470"' "$PY_SRC" && pass "source_rev_tag_is_470" || fail "source_rev_tag_is_470" "REV_TAG is not 470"
grep -q 'CRunnerEntry(17,"./470_kernel_maxd16","NQ_BLOCK=64 NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 "' "$PY_SRC" && grep -q 'CRunnerEntry(18,"./470_kernel_n26","NQ_BLOCK=64 NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 "' "$PY_SRC" && grep -q 'CRunnerEntry(19,"./470_kernel_n27","NQ_BLOCK=64 NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 "' "$PY_SRC" && pass "source_table_entries (depth <= 17 -> ./470_kernel_maxd16, 18 -> ./470_kernel_n26, 19 -> ./470_kernel_n27)" || fail "source_table_entries" "the three entries are not there"
grep -q '^  elif N>=22 and N<=27:$' "$PY_SRC" && ! grep -q '^  elif N==27:$' "$PY_SRC" && pass "py_N27_has_7_preset_queens" || fail "py_N27_preset" "select_dynamic_preset_queens does not give 7 for N = 27"
grep -q 'd18only_469.bin" if N==26 else f"{stream_fname}.soa_ref_361.bin.d19only_470.bin"' "$PY_SRC" && grep -q '"MAXDEPTH=18 " if fdepth==18 else "MAXDEPTH=19 "' "$PY_SRC" && grep -q '"470_sched_sort.py" if N>=26' "$PY_SRC" && pass "py_N27_input_names (N = 26 keeps d18only_469; N = 27: d19only_470, MAXDEPTH=19; 470_sched_sort.py)" || fail "py_N27_input_names" "a name is missing"
grep -q '^def preset_queens_for_sc(N:int,j:int,preset_queens:int)->int:$' "$PY_SRC" && [[ "$(grep -c 'preset_queens_for_sc(N, *j, *preset_queens)' "$PY_SRC")" == "2" ]] && pass "py_preset_rule_present (preset_queens_for_sc, used by both generators)" || fail "py_preset_rule" "preset_queens_for_sc is missing or not used twice"
grep -q 'refuse_p5_records(h_ctrl0, m, "gpu")' "$CU_SRC" && grep -q 'refuse_p5_records(ctrl0_a, m, "cpu")' "$CU_SRC" && pass "cu_refuses_functions_8_to_11 (GPU program and CPU harness)" || fail "cu_p5_gate" "refuse_p5_records is not called at both loads"
grep -q '^A10G_FINAL_DEFAULT_MAX_BLOCKS:int=1120 ' "$PY_SRC" && pass "py_default_shape_is_1120" || fail "py_default_shape_is_1120" "A10G_FINAL_DEFAULT_MAX_BLOCKS is not 1120"
awk '/^import gpu$/{exit} {print}' "$PY_SRC" | grep -q '^470 (' && pass "py_revision_note_present" || fail "py_revision_note_present" "the text before 'import gpu' has no note that starts with '470 ('"
grep -q 'rev470' "$CU_SRC" && grep -q '^#define QMRV_N26 0 ' "$CU_SRC" && grep -q '^#define QMRV_N27 0 ' "$CU_SRC" && pass "cu_header_note_and_switches (QMRV_N26 0 and QMRV_N27 0 are the defaults)" || fail "cu_header_note_and_switches" "no rev470 note or no '#define QMRV_N26 0 ' / '#define QMRV_N27 0 '"
ppsha() { gcc -E -P -x c "$@" "$CU_SRC" 2>/dev/null | awk '/^static uint64_t process_queue_mrv\(/{f=1} f{print} f&&/^}/{exit}' | sha256sum | cut -c1-16; }
PD="$(ppsha)"; PS="$(ppsha $N26_FLAGS)"; PN="$(ppsha $N27_FLAGS)"
[[ "$PD" == "$PP_SHA_D" ]] && pass "cu_default_search_text_is_468s (sha $PD)" || { fail "cu_default_search_text" "sha $PD, 468's text is $PP_SHA_D"; summary_exit; }
[[ "$PS" == "$PP_SHA_S" ]] && pass "cu_N26_search_text_is_469s (sha $PS)" || { fail "cu_N26_search_text" "sha $PS, 469's is $PP_SHA_S"; summary_exit; }
[[ "$PN" == "$PP_SHA_N" ]] && pass "cu_N27_search_text (sha $PN: 468's with 20 for 18)" || { fail "cu_N27_search_text" "sha $PN, expected $PP_SHA_N"; summary_exit; }
[[ "$FAIL" -gt 0 ]] && summary_exit
mkdir -p "$LOGDIR/sass" "$LOGDIR/bins"; pass "logdir_created[$LOGDIR]"
{ echo "=== $REV env (pre) $(date -Is) ==="; nvidia-smi 2>&1; "$NVCC" --version 2>&1; gcc --version 2>&1 | head -1; nproc; free -g; df -h .; } > "$LOGDIR/00_env_pre.txt" 2>&1

banner "Building"
frame_of() { grep -A2 'Function properties for _Z15kernel_qmrv_gpu' "$1" | tr '\n' ' ' | grep -o '[0-9]* bytes stack frame, [0-9]* bytes spill stores.*Used [0-9]* registers' | sed 's/, [0-9]* bytes spill loads ptxas info *: /, /'; }
declare -A CELL_BIN=([D]="$CU_BIN" [S]="$N26_BIN" [N]="$N27_BIN"); declare -A CELL_FLAGS=([D]="" [S]="$N26_FLAGS" [N]="$N27_FLAGS"); declare -A C_SHA=(); declare -A C_REAL=(); declare -A C_FR=()
for c in D S N; do
  cb="${CELL_BIN[$c]}"; rm -f "$cb"; "$NVCC" -O3 -arch="$ARCH" -lineinfo -Xptxas -v ${CELL_FLAGS[$c]} -o "$cb" "$CU_SRC" -lcuda > "$LOGDIR/05_nvcc_${REV}_${c}.log" 2>&1
  [[ -x "$cb" ]] && pass "nvcc_build[$cb]" || { fail "nvcc_build[$cb]" "$(grep -i error "$LOGDIR/05_nvcc_${REV}_${c}.log" | head -3)"; summary_exit; }
  "$CUOBJDUMP" -sass "./$cb" > "$LOGDIR/sass/${cb}.txt" 2>&1
  read -r s_sha s_real <<< "$(sass_stat "$LOGDIR/sass/${cb}.txt" kernel_qmrv_gpu)"; C_SHA[$c]="$s_sha"; C_REAL[$c]="$s_real"; C_FR[$c]="$(frame_of "$LOGDIR/05_nvcc_${REV}_${c}.log")"
done
if [[ "$SASS_CHECK" != "1" ]]; then info "S9 / S11 / S12" "not checked (SASS_CHECK=$SASS_CHECK): default ${C_SHA[D]} ${C_REAL[D]}, N26 ${C_SHA[S]} ${C_REAL[S]}, N27 ${C_SHA[N]} ${C_REAL[N]}"
else
  if [[ "${C_SHA[D]}" == "$QMRV_SHA_D" && "${C_REAL[D]}" == "$QMRV_REAL_D" && "${C_FR[D]}" == "96 bytes stack frame"* ]]; then pass "S9_default_build_is_468s_kernel (sha ${C_SHA[D]}, real ${C_REAL[D]}; ${C_FR[D]})"
  else fail "S9_default_build_differs_from_468" "sha ${C_SHA[D]} real ${C_REAL[D]}, 468 is $QMRV_SHA_D / $QMRV_REAL_D at 96 B (${C_FR[D]})"; summary_exit; fi
  if [[ "${C_SHA[S]}" == "$QMRV_SHA_S" && "${C_REAL[S]}" == "$QMRV_REAL_S" && "${C_FR[S]}" == "104 bytes stack frame"*"Used 48 registers" ]]; then pass "S11_N26_build_is_469s_kernel (sha ${C_SHA[S]}, real ${C_REAL[S]}; ${C_FR[S]})"
  else fail "S11_N26_build_differs_from_469" "sha ${C_SHA[S]} real ${C_REAL[S]} (${C_FR[S]}); 469 is $QMRV_SHA_S / $QMRV_REAL_S, 104 B, 48 registers"; summary_exit; fi
  if [[ "${C_SHA[N]}" == "$QMRV_SHA_N" && "${C_REAL[N]}" == "$QMRV_REAL_N" && "${C_FR[N]}" == "112 bytes stack frame"*"Used 48 registers" ]]; then pass "S12_N27_build_as_counted (sha ${C_SHA[N]}, real ${C_REAL[N]}; ${C_FR[N]})"
  else fail "S12_N27_build_differs" "sha ${C_SHA[N]} real ${C_REAL[N]} (${C_FR[N]}); counted off the machine: $QMRV_SHA_N / $QMRV_REAL_N, 112 B, 48 registers"; summary_exit; fi
fi
gcc -O2 -x c -DQMRV_STATS -o "$LOGDIR/bins/cpu_d" "$CU_SRC" -lm > "$LOGDIR/07_gcc.log" 2>&1; gcc -O2 -x c -DQMRV_STATS $N27_FLAGS -o "$LOGDIR/bins/cpu_n" "$CU_SRC" -lm >> "$LOGDIR/07_gcc.log" 2>&1; gcc -O2 -x c -DQMRV_STATS $N26_FLAGS -o "$LOGDIR/bins/cpu_s" "$CU_SRC" -lm >> "$LOGDIR/07_gcc.log" 2>&1
gcc -O3 -march=native -fopenmp -o "$LOGDIR/bins/ref_dfs" "$REF_SRC" >> "$LOGDIR/07_gcc.log" 2>&1
gcc -O3 -march=native -fopenmp -o "$LOGDIR/bins/plain_count" "$PLAIN_SRC" >> "$LOGDIR/07_gcc.log" 2>&1
[[ -x "$LOGDIR/bins/cpu_d" && -x "$LOGDIR/bins/cpu_n" && -x "$LOGDIR/bins/cpu_s" && -x "$LOGDIR/bins/ref_dfs" && -x "$LOGDIR/bins/plain_count" ]] && pass "gcc_builds (the kernel's CPU harness: default, N26 and N27; 470_ref_dfs; 470_plain_count)" || { fail "gcc_build" "$(grep -m2 error "$LOGDIR/07_gcc.log")"; summary_exit; }
rm -f "$PY_BIN"; "$CODON" build -release "$PY_SRC" > "$LOGDIR/06_codon_${REV}.log" 2>&1
[[ -x "$PY_BIN" ]] && pass "CB_codon_build[$PY_BIN]" || { fail "CB_codon_build" "$(tail -2 "$LOGDIR/06_codon_${REV}.log")"; summary_exit; }

banner "R27 (CPU): N = 27 records -- the plain count, the reference and the N27 build of the kernel, a record"
B="$LOGDIR/bins"
if [[ "$R27_BIG" == "1" ]]; then python3 "$GENS" "$PY_SRC" 27 7 120 60 -1 "$B/n27_big.bin" 0,12,19,23 > "$LOGDIR/r27_gen.log" 2>&1; else : > "$B/n27_big.bin"; : > "$B/n27_big.bin.plain"; : > "$LOGDIR/r27_gen.log"; fi
: > "$B/n27_cured.bin"; : > "$B/n27_cured.bin.plain"
info "R27" "making the records (plain Python; the two start constellations with 10 preset queens have 7 million records each: about 3 GB of memory, some minutes)"
for x in $CURED_SC; do python3 "$GENS" "$PY_SRC" 27 7 "$NSC27" "$x" 2 "$B/n27_c1.bin" >> "$LOGDIR/r27_gen.log" 2>&1; cat "$B/n27_c1.bin" >> "$B/n27_cured.bin"; cat "$B/n27_c1.bin.plain" >> "$B/n27_cured.bin.plain"; done
cat "$B/n27_big.bin" "$B/n27_cured.bin" > "$B/n27_check.bin"; cat "$B/n27_big.bin.plain" "$B/n27_cured.bin.plain" > "$B/n27_check.plain"
sb="$(sha256sum "$B/n27_big.bin" | cut -c1-16)"; su="$(sha256sum "$B/n27_cured.bin" | cut -c1-16)"
R27N=$(( $(stat -c %s "$B/n27_check.bin") / 28 )); R27BIGN=$(( $(stat -c %s "$B/n27_big.bin") / 28 ))
if [[ "$su" == "$SHA_CURED" && ( "$R27_BIG" != "1" || "$sb" == "$SHA_BIG" ) && "$(wc -l < "$B/n27_check.plain")" == "$R27N" ]]; then pass "R27_records_made ($R27N records: $R27BIGN with 20 rows (function ids 0, 12, 19, 23), 2 from each of 12 start constellations with 10, 9 and 8 preset queens; the bytes plain Python made off the machine)"
else fail "R27_records" "20-row sha $sb (expected $SHA_BIG), cured sha $su (expected $SHA_CURED): $(tail -1 "$LOGDIR/r27_gen.log" | cut -c1-120)"; summary_exit; fi
[[ "$R27_BIG" == "1" ]] || info "R27_BIG=0" "the four 20-row records are left out: a quick pass of the script, NOT the validation"
python3 -c 'import sys
s = bytearray(open(sys.argv[1], "rb").read()[-28:]); s[12] = (s[12] & 0xE0) | 9; open(sys.argv[2], "wb").write(bytes(s))' "$B/n27_check.bin" "$B/n27_p5.bin"
NQ_LOGIC=qmrv "$B/cpu_n" 27 "$B/n27_p5.bin" /dev/null > "$LOGDIR/r27_p5_refused.log" 2>&1; rc=$?
[[ "$rc" == "4" ]] && grep -q 'record(s) of the functions 8..11' "$LOGDIR/r27_p5_refused.log" && pass "P5_kernel_refuses_a_record_of_the_functions_8_to_11 (rc 4)" || { fail "P5_gate" "rc=$rc ($(tail -1 "$LOGDIR/r27_p5_refused.log" | cut -c1-120))"; summary_exit; }
NQ_LOGIC=qmrv "$B/cpu_d" 27 "$B/n27_check.bin" /dev/null > "$LOGDIR/r27_default_refuses.log" 2>&1; rc=$?; NQ_LOGIC=qmrv "$B/cpu_s" 27 "$B/n27_check.bin" /dev/null > "$LOGDIR/r27_n26_refuses.log" 2>&1; rc2=$?
[[ "$rc" == "3" && "$rc2" == "3" ]] && pass "R27_default_and_N26_builds_refuse_N27 (rc 3: N <= 26 keeps its own binaries)" || { fail "R27_other_builds_refuse_N27" "rc=$rc (default), $rc2 (N26)"; summary_exit; }
NQ_LOGIC=rowscan "$B/cpu_n" 27 "$B/n27_check.bin" /dev/null > "$LOGDIR/r27_rowscan.log" 2>&1
grep -q "rows_overflow=0 .*table_ne_masks=0 verdict=OK" "$LOGDIR/r27_rowscan.log" && { [[ "$R27_BIG" != "1" ]] || grep -q "max_rows=20 " "$LOGDIR/r27_rowscan.log"; } && pass "R27_rowscan ($(grep -o 'min_rows=[0-9]* max_rows=[0-9]* max_pos=[0-9]*' "$LOGDIR/r27_rowscan.log" | head -1))" || { fail "R27_rowscan" "$(tail -1 "$LOGDIR/r27_rowscan.log" | cut -c1-160)"; summary_exit; }
T0=$(date +%s)
P=$(( NCPU < R27N ? NCPU : R27N )); deal "$B/n27_check.bin" "$P" "$B/r27p"; H=$(( NCPU / 2 )); [[ "$H" -ge 1 ]] || H=1
info "R27" "running: the plain count and the reference ($H threads each, side by side), then the kernel's CPU harness ($P processes), $R27N records; a 20-row record is 3 .. 6 minutes of one core in each of the three; about 15 minutes on 8 vCPU"
( OMP_NUM_THREADS="$H" "$B/plain_count" "$B/n27_check.plain" "$B/n27_plain.bin" > "$LOGDIR/r27_plain.log" 2>&1 ) & PPID1=$!
( OMP_NUM_THREADS="$H" "$B/ref_dfs" 27 "$B/n27_check.bin" "$B/n27_ref.bin" > "$LOGDIR/r27_ref.log" 2>&1 ) & PPID2=$!
wait "$PPID1" "$PPID2"
PL_TOT="$(field "$LOGDIR/r27_plain.log" total_sum)"
if [[ -n "$PL_TOT" && "$(stat -c %s "$B/n27_plain.bin")" -eq $(( R27N * 8 )) ]] && cmp -s "$B/n27_plain.bin" "$B/n27_ref.bin"; then pass "R27_plain_count_equals_the_reference_per_record ($R27N records, total_sum=$PL_TOT; $(( $(date +%s) - T0 )) s)"
else fail "R27_plain_vs_reference" "the plain count (total ${PL_TOT:-?}) and the reference (total $(field "$LOGDIR/r27_ref.log" total_sum)) differ in a record: $(cmp "$B/n27_plain.bin" "$B/n27_ref.bin" 2>&1 | head -1)"; summary_exit; fi
RPIDS=(); for ((j=0;j<P;j++)); do ( NQ_LOGIC=qmrv timeout "$CPU_TIMEOUT" "$B/cpu_n" 27 "$(printf '%s%03d.bin' "$B/r27p" "$j")" "$(printf '%s%03d.out' "$B/r27p" "$j")" > "$LOGDIR/r27_k$(printf %03d "$j").log" 2>&1 ) & RPIDS+=($!); done; wait "${RPIDS[@]}"
gather "$B/n27_k.bin" "$R27N" "$P" "$B/r27p"
REF_TOT="$(field "$LOGDIR/r27_ref.log" total_sum)"; REF_SHA16="$(sha256sum "$B/n27_ref.bin" 2>/dev/null | cut -c1-16)"
K_TRIPS="$(cat "$LOGDIR"/r27_k*.log | grep -o ' trips=[0-9]*' | cut -d= -f2 | awk '{s+=$1} END{printf "%.0f", s}')"
if [[ -n "$REF_TOT" && "$(stat -c %s "$B/n27_ref.bin")" -eq $(( R27N * 8 )) ]] && cmp -s "$B/n27_ref.bin" "$B/n27_k.bin" && grep -q 'mrv_rows=20 ' "$LOGDIR/r27_k000.log"; then
  pass "R27_kernel_N27_build_equals_the_reference_per_record ($R27N records of N = 27, 17 .. 20 rows; total_sum=$REF_TOT; results sha $REF_SHA16; trips ${K_TRIPS:-?}; $(( $(date +%s) - T0 )) s)"
else fail "R27_kernel_vs_reference" "the per-record counts differ, or a run did not finish (ref total ${REF_TOT:-?}; $(grep -h -m1 'MRV-\|OVERFLOW\|ERROR' "$LOGDIR"/r27_k*.log | head -1 | cut -c1-120)) ($LOGDIR/r27_*.log)"; summary_exit; fi
WANT_RES="$SHA_RES"; [[ "$R27_BIG" == "1" ]] || WANT_RES="$SHA_RES_CURED"
[[ "$REF_SHA16" == "$WANT_RES" ]] && pass "R27_counts_are_the_ones_made_off_the_machine (sha $REF_SHA16)" || { fail "R27_counts_vs_off_machine" "results sha $REF_SHA16, off the machine $WANT_RES"; summary_exit; }
# the K27 set: the cured records and the smallest 20-row one (function id 23: the last of the four) -- the GPU gives one thread to a record
python3 -c 'import sys
rec = open(sys.argv[1], "rb").read(); res = open(sys.argv[2], "rb").read(); nb = int(sys.argv[3]); n = len(rec) // 28
pick = list(range(nb, n)) + ([nb - 1] if nb else [])
open(sys.argv[4], "wb").write(b"".join(rec[28 * i:28 * i + 28] for i in pick)); open(sys.argv[5], "wb").write(b"".join(res[8 * i:8 * i + 8] for i in pick))' "$B/n27_check.bin" "$B/n27_ref.bin" "$R27BIGN" "$B/n27_kset.bin" "$B/n27_kset_ref.bin"
K27N=$(( $(stat -c %s "$B/n27_kset.bin") / 28 )); K27_TOT="$(python3 -c 'import sys, array
a = array.array("Q"); a.frombytes(open(sys.argv[1], "rb").read()); print(sum(a))' "$B/n27_kset_ref.bin")"
cp "$B/n27_check.bin" "$LOGDIR/n27_check.bin"; cp "$B/n27_ref.bin" "$LOGDIR/n27_check_ref.bin"
if [[ "$GPU" != "1" ]]; then info "GPU" "GPU=0: stopping before the GPU"; summary_exit; fi

apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr -d ' ' | tr '\n' ' ')"
if [[ -n "${apps// /}" ]]; then info "GPU_in_use" "compute process(es) present: $apps-- the GPU steps are NOT run. Everything up to here stands; run the script again when the GPU is free"; summary_exit; fi
NGPU="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU')"
echo "time,sm_mhz,mem_mhz,power_w,temp_c,util_pct" > "$LOGDIR/clk.tsv"
( while true; do nvidia-smi -i 0 --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader,nounits 2>/dev/null; sleep "$CLK_INTERVAL"; done ) >> "$LOGDIR/clk.tsv" 2>/dev/null &
CLK_PID=$!

banner "G: ./$PY_BIN -g 21 22   (the .py's path, the default binary; builds the N=21 / 22 inputs when they are missing)"
for n in 21 22; do   # the .py looks for its inputs in this directory: copy the ones the other directory has (real files, not links)
  [[ -s "${IN[$n]}" ]] && continue; st="${IN[$n]%%.bin*}.bin"; o="../15Bit_codon_GPU_C-Runner"
  if [[ -s "$o/${IN[$n]}" ]]; then for f in "$st" "$st.done" "${IN[$n]%.sched394f.bin}" "${IN[$n]}"; do [[ -e "$o/$f" && ! -e "$f" ]] && cp -p "$o/$f" .; done; info "input_copied[N=$n]" "from $o (the stream, the filtered file and the sched file)"; fi
done
CL="${REV}_crunner_logs"; [[ -d "$CL" ]] && mv "$CL" "${CL}.before_${TS}"
touch "$LOGDIR/.g_start"
env -u NQ_REC_OUT -u NQ_MAX_BLOCKS -u NQ_BLOCK -u NQ_LOGIC CUDA_VISIBLE_DEVICES=0 "./$PY_BIN" -g 21 22 > "$LOGDIR/g_stdout.log" 2>&1; G_RC=$?
cp -rp "$CL" "$LOGDIR/" 2>/dev/null || true
grep -E '^ *2[0-9]:' "$LOGDIR/g_stdout.log" | sed 's/^/      /'
declare -A GMS=(); declare -A GSHA=()
for n in 21 22; do
  lg="$CL/crunner_${CU_BIN}_N${n}.log"; kms="$(field "$lg" kernel_ms)"; tot="$(field "$lg" total_sum)"
  out="$(ls -t "/tmp/crunner_N${n}_results_reordered.bin" "/tmp/crunner_N${n}_results.bin" 2>/dev/null | head -1)"; sha="-"
  [[ -n "$out" && "$out" -nt "$LOGDIR/.g_start" ]] && sha="$(sha256sum "$out" | cut -c1-16)"
  read -r c_sm c_pw c_tc c_n c_hist <<< "$(clk_stat "$LOGDIR/clk.tsv" "$(stat -c %Y "$lg" 2>/dev/null || echo 0)" "${kms:-0}")"
  if [[ "$G_RC" == "0" && -n "$kms" && "$tot" == "${ORACLE[$n]}" && "$sha" != "-" ]] && grep -q '\[gpu-run-correctness\] MATCH' "$lg" && grep -q "\[gpu-logic\].*logic=qmrv.*qmrv_jmp=1" "$lg" && grep -q 'local_bytes_per_thread=96 ' "$lg"; then
    GMS[$n]="$kms"; GSHA[$n]="$sha"
    pass "G$n [-g, ./$CU_BIN] kernel_ms=$kms ($(hms "$kms")) total_sum=$tot MATCH, 96 B = $(ratio "$kms" "${PROD[$n]}") x 468's ${PROD[$n]} on NQ_CRunner (SM $c_sm MHz: $c_hist; $c_pw W, $c_tc C)"
    [[ "${sha:0:8}" == "${BINSHA[$n]}" ]] && pass "G${n}_results_are_production_s (sha ${BINSHA[$n]})" || info "G${n}_results_sha" "$sha (production's on NQ_CRunner is ${BINSHA[$n]}: the input here has another record order?)"
  else fail "G$n" "rc=$G_RC total_sum=${tot:-?} kernel_ms=${kms:-?} results sha $sha, or the log lacks MATCH / qmrv_jmp=1 / 96 B ($lg; $(tail -1 "$LOGDIR/g_stdout.log" | cut -c1-100))"; fi
done
[[ "$FAIL" -gt 0 ]] && summary_exit
declare -A INP
for n in 21 22 23 24 25 26; do INP[$n]="$(locate "${IN[$n]}")"; done
for n in 21 22; do [[ -n "${INP[$n]}" ]] && pass "input_located[N=$n] ${INP[$n]}" || { fail "input_located[N=$n]" "${IN[$n]} not found after -g"; summary_exit; }; done

banner "T / RS / SS (CPU): the N27 build against the default on N = 21 .. 25 and against the N26 build on N = 26; the gate; the sorter"
stats_of() { grep -m1 '^\[qmrv-stats\]' "$1" 2>/dev/null; }
TPIDS=()
for n in 21 22 23 24 25; do
  [[ -n "${INP[$n]}" ]] || { info "T[N=$n]" "input ${IN[$n]} not found: left out"; continue; }
  off=$(( ${EVERY[$n]} / 2 )); [[ "$n" == "21" ]] && off=0
  python3 -c 'import sys, os
src, dst, k, off = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
n = os.path.getsize(src) // 28
with open(src, "rb") as f, open(dst, "wb") as g:
    for i in range(off, n, k):
        f.seek(28 * i); g.write(f.read(28))' "${INP[$n]}" "$B/slice_N$n.bin" "${EVERY[$n]}" "$off"
  ( NQ_LOGIC=qmrv timeout "$CPU_TIMEOUT" "$B/cpu_d" "$n" "$B/slice_N$n.bin" "$B/s${n}_d.bin" > "$LOGDIR/cpu_N${n}_d.log" 2>&1 ) & TPIDS+=($!)
  ( NQ_LOGIC=qmrv timeout "$CPU_TIMEOUT" "$B/cpu_n" "$n" "$B/slice_N$n.bin" "$B/s${n}_n.bin" > "$LOGDIR/cpu_N${n}_n.log" 2>&1 ) & TPIDS+=($!)
done
wait "${TPIDS[@]}"      # not a bare wait: the clock sampler is a background job too
if [[ -n "${INP[26]}" ]]; then   # 470: N = 26 -- the N27 build against the N26 build (the default refuses N = 26); after the others, it is the heaviest
  python3 -c 'import sys, os
src, dst, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
n = os.path.getsize(src) // 28
with open(src, "rb") as f, open(dst, "wb") as g:
    for i in range(k // 2, n, k):
        f.seek(28 * i); g.write(f.read(28))' "${INP[26]}" "$B/slice_N26.bin" "${EVERY[26]}"
  ( NQ_LOGIC=qmrv timeout "$CPU_TIMEOUT" "$B/cpu_s" 26 "$B/slice_N26.bin" "$B/s26_d.bin" > "$LOGDIR/cpu_N26_d.log" 2>&1 ) & T26A=$!
  ( NQ_LOGIC=qmrv timeout "$CPU_TIMEOUT" "$B/cpu_n" 26 "$B/slice_N26.bin" "$B/s26_n.bin" > "$LOGDIR/cpu_N26_n.log" 2>&1 ) & T26B=$!
  wait "$T26A" "$T26B"
else info "T[N=26]" "input ${IN[26]} not found: left out"; fi
for n in 21 22 23 24 25 26; do
  [[ -n "${INP[$n]}" ]] || continue
  recs=$(( $(stat -c %s "$B/slice_N$n.bin") / 28 )); td="$(grep -o ' trips=[0-9]*' "$LOGDIR/cpu_N${n}_d.log" | head -1 | cut -d= -f2)"
  if [[ -z "$td" || -z "$(stats_of "$LOGDIR/cpu_N${n}_n.log")" ]]; then
    if [[ "$n" == "21" ]]; then fail "T[N=21]_no_reading" "not finished within $CPU_TIMEOUT"; else info "T[N=$n]" "not finished within $CPU_TIMEOUT ($recs records): no reading"; fi
  elif cmp -s "$B/s${n}_d.bin" "$B/s${n}_n.bin" && [[ "$(stats_of "$LOGDIR/cpu_N${n}_d.log")" == "$(stats_of "$LOGDIR/cpu_N${n}_n.log")" ]] && grep -q 'mrv_rows=20 ' "$LOGDIR/cpu_N${n}_n.log"; then
    pass "T[N=$n] the N27 build == $([[ "$n" == "26" ]] && echo "the N26 build" || echo "the default"): a record's result and every counter ($recs records, trips $td$([[ "$td" == "${TRIPS[$n]:-}" ]] && echo " = 468's T step"))"
  else fail "T[N=$n]_N27_vs_default" "the per-record outputs or the counters differ ($LOGDIR/cpu_N${n}_*.log)"; fi
done
NQ_LOGIC=rowscan "$B/cpu_n" 21 "${INP[21]}" /dev/null > "$LOGDIR/rowscan_N21.log" 2>&1
grep -q 'table_ne_masks=0 verdict=OK' "$LOGDIR/rowscan_N21.log" && pass "RS_rowscan_N21_with_the_N27_build ($(grep -o 'records=[0-9]*' "$LOGDIR/rowscan_N21.log" | head -1), $(grep -o 'max_rows=[0-9]* max_pos=[0-9]*' "$LOGDIR/rowscan_N21.log" | head -1))" || fail "RS_rowscan_N21" "$(tail -1 "$LOGDIR/rowscan_N21.log" | cut -c1-160)"
for n in 21 22; do
  filt="${INP[$n]%.sched394f.bin}"
  if [[ -s "$filt" ]]; then
    python3 "$SORTER" sched "$filt" "$B/sorted_N$n.bin" > "$LOGDIR/ss_N$n.log" 2>&1
    cmp -s "$B/sorted_N$n.bin" "${INP[$n]}" && pass "SS[N=$n] 470_sched_sort.py == 394f's sched file, byte for byte ($(grep -o 'records=[0-9]*' "$LOGDIR/ss_N$n.log" | head -1))" || fail "SS[N=$n]" "the sorter's output differs from ${INP[$n]} ($(tail -1 "$LOGDIR/ss_N$n.log" | cut -c1-120))"
    rm -f "$B/sorted_N$n.bin"
  else info "SS[N=$n]" "the filtered file $filt is not there: left out"; fi
done
[[ "$FAIL" -gt 0 ]] && summary_exit

banner "K27 (GPU): ./$N27_BIN on $K27N of the R27 records -- the reference's count for every record   (about 15 minutes: one thread a record)"
# the per-record values are in the file NQ_REC_OUT names (the <out> argument is those values folded into stride slots)
env NQ_REC_OUT="$B/n27_gpu_rec.bin" CUDA_VISIBLE_DEVICES=0 NQ_MAX_BLOCKS=1120 NQ_BLOCK=64 NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 "./$N27_BIN" 27 "$B/n27_kset.bin" "$B/n27_gpu.bin" "$K27_TOT" > "$LOGDIR/k27_gpu.log" 2>&1; rc=$?
cp "$B/n27_gpu_rec.bin" "$LOGDIR/n27_kset_gpu_rec.bin" 2>/dev/null
if [[ "$rc" == "0" ]] && cmp -s "$B/n27_gpu_rec.bin" "$B/n27_kset_ref.bin" && grep -q '\[gpu-run-correctness\] MATCH' "$LOGDIR/k27_gpu.log" && grep -q '\[gpu-logic\].*mrv_rows=20 ' "$LOGDIR/k27_gpu.log" && grep -q 'local_bytes_per_thread=112 ' "$LOGDIR/k27_gpu.log"; then
  pass "K27_gpu_N27_binary_equals_the_reference_and_the_plain_count_per_record ($K27N records$([[ "$R27_BIG" == "1" ]] && echo ", one of them with 20 rows"), total_sum=$K27_TOT, 112 B; kernel_ms=$(field "$LOGDIR/k27_gpu.log" kernel_ms))"
else fail "K27_gpu_vs_reference" "rc=$rc total_sum=$(field "$LOGDIR/k27_gpu.log" total_sum) (reference $K27_TOT), or the results differ / no 20 rows / no 112 B ($LOGDIR/k27_gpu.log)"; summary_exit; fi
[[ "$R27_BIG" != "1" || "$(sha256sum "$B/n27_gpu_rec.bin" | cut -c1-16)" == "$SHA_RES_K" ]] && pass "K27_counts_are_the_ones_made_off_the_machine" || { fail "K27_counts_vs_off_machine" "sha $(sha256sum "$B/n27_gpu_rec.bin" | cut -c1-16), off the machine $SHA_RES_K"; summary_exit; }

printf 'cell\tN\tbinary\tkernel_ms\ttotal_sum\tresults_sha\tsm_mhz\tpower_w\ttemp_c\tclk_samples\n' > "$TSV"
declare -A CMS=()
run_cell() {   # <name> <D|N>: N = 21, the binary run directly on GPU 0
  local name="$1" c="$2" n=21; local cb="${CELL_BIN[$c]}" lg="$LOGDIR/cell_${name}.log" out="/tmp/${REV}_cell_${name}_results.bin" kms tot sha rc c_sm c_pw c_tc c_n c_hist want=96; [[ "$c" == "N" ]] && want=112
  rm -f "$out"
  env -u NQ_REC_OUT CUDA_VISIBLE_DEVICES=0 NQ_MAX_BLOCKS=1120 NQ_BLOCK=64 NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 "./$cb" "$n" "${INP[$n]}" "$out" "${ORACLE[$n]}" > "$lg" 2>&1; rc=$?
  kms="$(field "$lg" kernel_ms)"; tot="$(field "$lg" total_sum)"; sha="-"; [[ -s "$out" ]] && sha="$(sha256sum "$out" | cut -c1-16)"; rm -f "$out"
  read -r c_sm c_pw c_tc c_n c_hist <<< "$(clk_stat "$LOGDIR/clk.tsv" "$(stat -c %Y "$lg")" "${kms:-0}")"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$name" "$n" "$cb" "${kms:-?}" "${tot:-?}" "$sha" "$c_sm" "$c_pw" "$c_tc" "$c_n" >> "$TSV"
  if [[ "$rc" == "0" && -n "$kms" && "$tot" == "${ORACLE[$n]}" && "$sha" == "${GSHA[$n]}" ]] && grep -q '\[gpu-run-correctness\] MATCH' "$lg" && grep -q '\[gpu-config\] BLOCK=64 MAX_BLOCKS=1120 ' "$lg" && grep -q "local_bytes_per_thread=$want " "$lg"; then
    CMS[$name]="$kms"; pass "cell_${name} [N=$n, $c, $want B] kernel_ms=$kms ($(hms "$kms")) MATCH, the -g run's results.bin (SM $c_sm MHz: $c_hist; $c_pw W, $c_tc C)"
  else fail "cell_${name}" "rc=$rc total_sum=${tot:-?} kernel_ms=${kms:-?} results sha ${sha} (the -g run's ${GSHA[$n]}), or no MATCH / 64x1120 / $want B ($lg)"; fi
}
mean2() { awk -v a="${1:-0}" -v b="${2:-0}" 'BEGIN{printf "%.3f", (a+b)/2}'; }
banner "GPU: two warm-up runs (not read), then the N=21 cells D N N D   (D = the default = 468's kernel, N = ./$N27_BIN)"
run_cell W21a D; run_cell W21b D
for x in "21_D1 D" "21_N1 N" "21_N2 N" "21_D2 D"; do set -- $x; run_cell "$1" "$2"; done
[[ "$FAIL" -gt 0 ]] && summary_exit
D21="$(mean2 "${CMS[21_D1]}" "${CMS[21_D2]}")"; N21="$(mean2 "${CMS[21_N1]}" "${CMS[21_N2]}")"; R21="$(ratio "$N21" "$D21")"
info "N21" "D $D21 ms (the two: ${CMS[21_D1]}, ${CMS[21_D2]}; the warm-ups ${CMS[W21a]}, ${CMS[W21b]})   N $N21 ms (the two: ${CMS[21_N1]}, ${CMS[21_N2]})"
info "N21_N27_over_default" "$R21   (the same instructions; a thread's block 112 B for 96 B)"
if band "$R21" 0.99 1.02; then pass "P_N21_cells_in_band ($R21, registered 0.99 .. 1.02)"; else info "P_N21_cells_outside_statement" "$R21 (registered 0.99 .. 1.02)"; fi
kill "$CLK_PID" 2>/dev/null; wait "$CLK_PID" 2>/dev/null || true; CLK_PID=""

banner "C22: bash $RUNNER -- N=22 in 4 chunks on $NGPU GPU(s) with ./$N27_BIN"
N=22 INPUT="${INP[22]}" CHUNKS=4 ORACLE="${ORACLE[22]}" REF_SHA="${GSHA[22]}" CU_BIN="./$N27_BIN" LOGDIR="$LOGDIR/run22" bash "$RUNNER" > "$LOGDIR/c22_stdout.log" 2>&1; rc=$?
grep -E '^\[chunk-done\]|TIMING|^FAIL' "$LOGDIR/c22_stdout.log" | sed 's/^/      /' | cut -c1-200
C22MS="$(grep -o 'sum_kernel_ms=[0-9.]*' "$LOGDIR/c22_stdout.log" | head -1 | cut -d= -f2)"
if [[ "$rc" == "0" ]] && grep -q 'oracle_MATCH (the sum over the joined results)' "$LOGDIR/c22_stdout.log" && grep -q 'results_are_the_single_run_s' "$LOGDIR/c22_stdout.log"; then
  pass "C22_chunked_run [N=22, 4 chunks, $NGPU GPU(s), ./$N27_BIN] the oracle, and the joined results are the single run's results.bin; sum of the chunks' kernel_ms $C22MS = $(ratio "${C22MS:-0}" "${GMS[22]}") x the single run of the default (${GMS[22]})"
else fail "C22_chunked_run" "rc=$rc ($(grep -E '^FAIL' "$LOGDIR/c22_stdout.log" | head -2 | tr '\n' ' ' | cut -c1-200); $LOGDIR/c22_stdout.log)"; fi

banner "Verdict   (line: all HARD and N27 / default <= $LINE in the N=21 cells)"
PROJ="$(awk -v r="$R21" 'BEGIN{printf "%.0f", 1274670653 * 234907967154122528 / 22317699616364044 * r / 3.6e6}')"
info "N27_projection" "N=26 took 1,274,670,653 ms of kernel time in 64 chunks on NQ_CRunner2 (17.51 M solutions a ms, the chunks' tails in it); N=27 has 10.526 x the solutions; x $R21 for the block: about $PROJ GPU-hours = $(awk -v h="$PROJ" 'BEGIN{printf "%.0f", h/24}') days on 1 GPU, $(awk -v h="$PROJ" 'BEGIN{printf "%.0f", h/24/4}') days on 4, $(awk -v h="$PROJ" 'BEGIN{printf "%.0f", h/24/8}') days on 8 (GPU 0 here ran N=21 at $(ratio "${GMS[21]}" "${PROD[21]}") x 468's time)"
if [[ "$FAIL" -eq 0 ]] && le "$R21" "$LINE"; then info "RULE_MET" "N = 27 runs with ./$N27_BIN. Next: bash 470_build_input27.sh (no GPU). The long run waits for 471 (the chunks' tails)."
elif [[ "$FAIL" -eq 0 ]]; then info "RULE_NOT_MET" "the cells read $R21 > $LINE: look at the block before the long run"
else info "RULE_NOT_MET" "a HARD check failed"; fi
summary_exit
