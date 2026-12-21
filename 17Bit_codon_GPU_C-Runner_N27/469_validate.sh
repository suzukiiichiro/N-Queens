#!/usr/bin/env bash
# 469_validate.sh -- N = 26 support. One source, two binaries: ./469_kernel_maxd16 (the default build = 468's kernel, N <= 25) and
#   ./469_kernel_n26 (-DQMRV_N26=1: 19 row slots, N <= 26, a 104 B block). What is checked:
#   static -> nvcc default (S9: == 468's SASS, 96 B) -> nvcc N26 (S11: the SASS counted off the machine, 616 instructions, 104 B, 48
#   registers) -> gcc, codon ->
#   R26 (CPU, no input needed): N = 26 records made by plain Python from the .py's own functions (one record for each function id, 40
#       spread ones, and 2 from each of the 10 start constellations that get more preset queens), counted three ways: 469_plain_count.c
#       (the preset recursion carried to the last row: no function ids, no 32-bit words), 469_ref_dfs.c (a port of the .py's dfs_iter)
#       and the N26 build of the kernel -- the same count for every record. P5: the kernel refuses a record of the functions 8 .. 11 ->
#   G   ./469Py_kernel_maxd16_final -g 21 22 (the default binary through the .py; it builds the N=21 / 22 inputs when they are missing) ->
#   T (CPU: the N26 build == the default a record and in every counter, samples of N=21 .. 25), RS (rowscan), SS (469_sched_sort.py ==
#       394f's sched file, byte for byte, where the filtered file is there) ->
#   K26 (GPU: ./469_kernel_n26 on the R26 records == the reference, a record; about 10 minutes: 83 records are 83 threads) -> two warm-ups, the N=21 cells D N N D (N = the N26
#       binary: what the 104 B block costs) -> C22 (469_run26.sh: N=22 in 4 chunks on every GPU with the N26 binary: the oracle and
#       the single run's results.bin).
#   HARD: everything but the readings of time. REGISTERED: N / D in the N=21 cells 0.99 .. 1.02. Outside: INFO.
#   LINE (set before the run): all HARD and N / D <= 1.03 -> N = 26 runs with ./469_kernel_n26 as it is.
#   If a GPU is in use, the script stops before the GPU steps without a failure.
#
# Run:  bash 469_validate.sh 2>&1 | tee 469_validate_stdout.log
#       (8 vCPU: about 55 minutes -- builds 3, R26 about 25, -g 21 22 4, T 5, K26 10, the cells and C22 6.  48 vCPU: about 35.  GPU=0 stops before the GPU.)
set -u
REV=469
CU_SRC="${REV}_kernel_maxd16.cu"; PY_SRC="${REV}Py_kernel_maxd16_final.py"; CU_BIN="${REV}_kernel_maxd16"; N26_BIN="${REV}_kernel_n26"; PY_BIN="${REV}Py_kernel_maxd16_final"
REF_SRC="${REV}_ref_dfs.c"; PLAIN_SRC="${REV}_plain_count.c"; GENS="${REV}_gen_sample.py"; SORTER="${REV}_sched_sort.py"; RUNNER="${REV}_run26.sh"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"; CUOBJDUMP="${CUOBJDUMP:-/usr/local/cuda/bin/cuobjdump}"; CODON="${CODON:-codon}"; ARCH="${ARCH:-sm_86}"
GPU="${GPU:-1}"; SASS_CHECK="${SASS_CHECK:-1}"; R26_SPREAD="${R26_SPREAD:-1}"; CLK_INTERVAL="${CLK_INTERVAL:-2}"; CPU_TIMEOUT="${CPU_TIMEOUT:-60m}"; LINE="${LINE:-1.03}"
NCPU="$(nproc)"
N26_FLAGS="-DQMRV_N26=1"
QMRV_SHA_D=de5a076e63289e1c; QMRV_REAL_D=616; PP_SHA_D=b92451e82687d6c4          # 468's kernel
QMRV_SHA_N=e114f6f974d1d1f6; QMRV_REAL_N=616; PP_SHA_N=bd50cbe2c98b591a          # the N26 build, nvcc 13.0.88 off the machine
SHA_SPREAD=b5a10212e2161fec; SHA_COVER=2e51bf24119a63cb; SHA_CURED=32d57022bf7b4dfe   # the R26 records as plain Python made them off the machine
CURED_SC="13585 13586 13587 13588 13589 15400 15401 15402 17194 17195"            # the start constellations of N = 26 with j <= 14: 8 or 9 preset queens
declare -A IN=([21]="constellations_N21_6.bin.soa_ref_361.bin.maxd14only_363.bin.sched394f.bin" [22]="constellations_N22_7.bin.soa_ref_361.bin.maxd14only_363.bin.sched394f.bin" [23]="constellations_N23_7.bin.soa_ref_361.bin.maxd16only_413.bin.sched394f.bin" [24]="constellations_N24_7.bin.soa_ref_361.bin.d16only_415.bin.sched394f.bin" [25]="constellations_N25_7.bin.soa_ref_361.bin.d17only_417.bin.sched394f.bin")
declare -A ORACLE=([21]="${ORACLE21:-314666222712}" [22]="${ORACLE22:-2691008701644}")   # the env overrides are for trials of the script off the machine
declare -A PROD=([21]=20424.611 [22]=173459.422)                                  # 468's
declare -A BINSHA=([21]=aaee8e89 [22]=756cffdf)
declare -A EVERY=([21]=4000 [22]=60000 [23]=150000 [24]=400000 [25]=1500000)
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

banner "469: static   (line, set before the run: all HARD and N26 / default <= $LINE in the N=21 cells)"
for f in "$CU_SRC" "$PY_SRC" "$REF_SRC" "$PLAIN_SRC" "$GENS" "$SORTER" "$RUNNER" rev386_validation_helpers.py; do [[ -s "$f" ]] && pass "file_present[$f]" || { fail "file_present[$f]" "missing"; summary_exit; }; done
grep -q '^REV_TAG:str="469"' "$PY_SRC" && pass "source_rev_tag_is_469" || fail "source_rev_tag_is_469" "REV_TAG is not 469"
grep -q 'CRunnerEntry(17,"./469_kernel_maxd16","NQ_BLOCK=64 NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 "' "$PY_SRC" && grep -q 'CRunnerEntry(18,"./469_kernel_n26","NQ_BLOCK=64 NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 "' "$PY_SRC" && pass "source_table_entries (depth <= 17 -> ./469_kernel_maxd16, 18 -> ./469_kernel_n26)" || fail "source_table_entries" "the two entries are not there"
grep -q '^  elif N>=22 and N<=26:$' "$PY_SRC" && pass "py_N26_keeps_7_preset_queens" || fail "py_N26_preset" "select_dynamic_preset_queens does not keep 7 for N = 26"
grep -q 'd18only_469.bin' "$PY_SRC" && grep -q '"MAXDEPTH=18 "' "$PY_SRC" && grep -q '"469_sched_sort.py" if N>=26' "$PY_SRC" && pass "py_N26_input_names (d18only_469, MAXDEPTH=18, 469_sched_sort.py)" || fail "py_N26_input_names" "a name is missing"
grep -q '^def preset_queens_for_sc(N:int,j:int,preset_queens:int)->int:$' "$PY_SRC" && [[ "$(grep -c 'preset_queens_for_sc(N, *j, *preset_queens)' "$PY_SRC")" == "2" ]] && pass "py_preset_rule_present (preset_queens_for_sc, used by both generators)" || fail "py_preset_rule" "preset_queens_for_sc is missing or not used twice"
grep -q 'refuse_p5_records(h_ctrl0, m, "gpu")' "$CU_SRC" && grep -q 'refuse_p5_records(ctrl0_a, m, "cpu")' "$CU_SRC" && pass "cu_refuses_functions_8_to_11 (GPU program and CPU harness)" || fail "cu_p5_gate" "refuse_p5_records is not called at both loads"
grep -q '^A10G_FINAL_DEFAULT_MAX_BLOCKS:int=1120 ' "$PY_SRC" && pass "py_default_shape_is_1120" || fail "py_default_shape_is_1120" "A10G_FINAL_DEFAULT_MAX_BLOCKS is not 1120"
awk '/^import gpu$/{exit} {print}' "$PY_SRC" | grep -q '469' && pass "py_revision_note_present" || fail "py_revision_note_present" "the text before 'import gpu' does not name 469"
grep -q 'rev469' "$CU_SRC" && grep -q '^#define QMRV_N26 0 ' "$CU_SRC" && pass "cu_header_note_and_switch (QMRV_N26 0 is the default)" || fail "cu_header_note_and_switch" "no rev469 note or no '#define QMRV_N26 0 '"
ppsha() { gcc -E -P -x c "$@" "$CU_SRC" 2>/dev/null | awk '/^static uint64_t process_queue_mrv\(/{f=1} f{print} f&&/^}/{exit}' | sha256sum | cut -c1-16; }
PD="$(ppsha)"; PN="$(ppsha $N26_FLAGS)"
[[ "$PD" == "$PP_SHA_D" ]] && pass "cu_default_search_text_is_468s (sha $PD)" || { fail "cu_default_search_text" "sha $PD, 468's text is $PP_SHA_D"; summary_exit; }
[[ "$PN" == "$PP_SHA_N" ]] && pass "cu_N26_search_text (sha $PN: 468's with 19 for 18)" || { fail "cu_N26_search_text" "sha $PN, expected $PP_SHA_N"; summary_exit; }
[[ "$FAIL" -gt 0 ]] && summary_exit
mkdir -p "$LOGDIR/sass" "$LOGDIR/bins"; pass "logdir_created[$LOGDIR]"
{ echo "=== $REV env (pre) $(date -Is) ==="; nvidia-smi 2>&1; "$NVCC" --version 2>&1; gcc --version 2>&1 | head -1; nproc; free -g; df -h .; } > "$LOGDIR/00_env_pre.txt" 2>&1

banner "Building"
frame_of() { grep -A2 'Function properties for _Z15kernel_qmrv_gpu' "$1" | tr '\n' ' ' | grep -o '[0-9]* bytes stack frame, [0-9]* bytes spill stores.*Used [0-9]* registers' | sed 's/, [0-9]* bytes spill loads ptxas info *: /, /'; }
declare -A CELL_BIN=([D]="$CU_BIN" [N]="$N26_BIN"); declare -A CELL_FLAGS=([D]="" [N]="$N26_FLAGS"); declare -A C_SHA=(); declare -A C_REAL=(); declare -A C_FR=()
for c in D N; do
  cb="${CELL_BIN[$c]}"; rm -f "$cb"; "$NVCC" -O3 -arch="$ARCH" -lineinfo -Xptxas -v ${CELL_FLAGS[$c]} -o "$cb" "$CU_SRC" -lcuda > "$LOGDIR/05_nvcc_${REV}_${c}.log" 2>&1
  [[ -x "$cb" ]] && pass "nvcc_build[$cb]" || { fail "nvcc_build[$cb]" "$(grep -i error "$LOGDIR/05_nvcc_${REV}_${c}.log" | head -3)"; summary_exit; }
  "$CUOBJDUMP" -sass "./$cb" > "$LOGDIR/sass/${cb}.txt" 2>&1
  read -r s_sha s_real <<< "$(sass_stat "$LOGDIR/sass/${cb}.txt" kernel_qmrv_gpu)"; C_SHA[$c]="$s_sha"; C_REAL[$c]="$s_real"; C_FR[$c]="$(frame_of "$LOGDIR/05_nvcc_${REV}_${c}.log")"
done
if [[ "$SASS_CHECK" != "1" ]]; then info "S9 / S11" "not checked (SASS_CHECK=$SASS_CHECK): default ${C_SHA[D]} ${C_REAL[D]}, N26 ${C_SHA[N]} ${C_REAL[N]}"
else
  if [[ "${C_SHA[D]}" == "$QMRV_SHA_D" && "${C_REAL[D]}" == "$QMRV_REAL_D" && "${C_FR[D]}" == "96 bytes stack frame"* ]]; then pass "S9_default_build_is_468s_kernel (sha ${C_SHA[D]}, real ${C_REAL[D]}; ${C_FR[D]})"
  else fail "S9_default_build_differs_from_468" "sha ${C_SHA[D]} real ${C_REAL[D]}, 468 is $QMRV_SHA_D / $QMRV_REAL_D at 96 B (${C_FR[D]})"; summary_exit; fi
  if [[ "${C_SHA[N]}" == "$QMRV_SHA_N" && "${C_REAL[N]}" == "$QMRV_REAL_N" && "${C_FR[N]}" == "104 bytes stack frame"*"Used 48 registers" ]]; then pass "S11_N26_build_as_counted (sha ${C_SHA[N]}, real ${C_REAL[N]}; ${C_FR[N]})"
  else fail "S11_N26_build_differs" "sha ${C_SHA[N]} real ${C_REAL[N]} (${C_FR[N]}); counted off the machine: $QMRV_SHA_N / $QMRV_REAL_N, 104 B, 48 registers"; summary_exit; fi
fi
gcc -O2 -x c -DQMRV_STATS -o "$LOGDIR/bins/cpu_d" "$CU_SRC" -lm > "$LOGDIR/07_gcc.log" 2>&1; gcc -O2 -x c -DQMRV_STATS $N26_FLAGS -o "$LOGDIR/bins/cpu_n" "$CU_SRC" -lm >> "$LOGDIR/07_gcc.log" 2>&1
gcc -O3 -march=native -fopenmp -o "$LOGDIR/bins/ref_dfs" "$REF_SRC" >> "$LOGDIR/07_gcc.log" 2>&1
gcc -O3 -march=native -fopenmp -o "$LOGDIR/bins/plain_count" "$PLAIN_SRC" >> "$LOGDIR/07_gcc.log" 2>&1
[[ -x "$LOGDIR/bins/cpu_d" && -x "$LOGDIR/bins/cpu_n" && -x "$LOGDIR/bins/ref_dfs" && -x "$LOGDIR/bins/plain_count" ]] && pass "gcc_builds (the kernel's CPU harness: default and N26; 469_ref_dfs; 469_plain_count)" || { fail "gcc_build" "$(grep -m2 error "$LOGDIR/07_gcc.log")"; summary_exit; }
rm -f "$PY_BIN"; "$CODON" build -release "$PY_SRC" > "$LOGDIR/06_codon_${REV}.log" 2>&1
[[ -x "$PY_BIN" ]] && pass "CB_codon_build[$PY_BIN]" || { fail "CB_codon_build" "$(tail -2 "$LOGDIR/06_codon_${REV}.log")"; summary_exit; }

banner "R26 (CPU): N = 26 records -- the plain count, the reference and the N26 build of the kernel, a record"
B="$LOGDIR/bins"
python3 "$GENS" "$PY_SRC" 26 7 60 30 -1 "$B/n26_cover.bin" > "$LOGDIR/r26_gen.log" 2>&1
[[ "$R26_SPREAD" == "1" ]] && python3 "$GENS" "$PY_SRC" 26 7 1625 800 2 "$B/n26_spread.bin" >> "$LOGDIR/r26_gen.log" 2>&1 || : > "$B/n26_spread.bin"
: > "$B/n26_cured.bin"; : > "$B/n26_cured.bin.plain"; [[ "$R26_SPREAD" == "1" ]] || : > "$B/n26_spread.bin.plain"
for x in $CURED_SC; do python3 "$GENS" "$PY_SRC" 26 7 32496 "$x" 2 "$B/n26_c1.bin" >> "$LOGDIR/r26_gen.log" 2>&1; cat "$B/n26_c1.bin" >> "$B/n26_cured.bin"; cat "$B/n26_c1.bin.plain" >> "$B/n26_cured.bin.plain"; done
cat "$B/n26_cover.bin" "$B/n26_cured.bin" "$B/n26_spread.bin" > "$B/n26_check.bin"; cat "$B/n26_cover.bin.plain" "$B/n26_cured.bin.plain" "$B/n26_spread.bin.plain" > "$B/n26_check.plain"
sc="$(sha256sum "$B/n26_cover.bin" | cut -c1-16)"; ss="$(sha256sum "$B/n26_spread.bin" | cut -c1-16)"; su="$(sha256sum "$B/n26_cured.bin" | cut -c1-16)"
if [[ -n "${R26_FILE:-}" ]]; then cp "$R26_FILE" "$B/n26_check.bin"; cp "$R26_FILE.plain" "$B/n26_check.plain"; info "R26_records" "taken from R26_FILE=$R26_FILE (a trial of the script, not the validation)"; sc="$SHA_COVER"; ss="$SHA_SPREAD"; su="$SHA_CURED"; fi
R26N=$(( $(stat -c %s "$B/n26_check.bin") / 28 ))
if [[ "$sc" == "$SHA_COVER" && "$su" == "$SHA_CURED" && ( "$R26_SPREAD" != "1" || "$ss" == "$SHA_SPREAD" ) && "$(wc -l < "$B/n26_check.plain")" == "$R26N" ]]; then pass "R26_records_made ($R26N records: one for each of the 23 function ids N = 26 has, 2 from each of the 10 start constellations with more preset queens$([[ "$R26_SPREAD" == "1" ]] && echo ", 40 spread over 20 others"); the bytes plain Python made off the machine)"
else fail "R26_records" "cover sha $sc (expected $SHA_COVER), cured sha $su (expected $SHA_CURED), spread sha $ss (expected $SHA_SPREAD): $(tail -1 "$LOGDIR/r26_gen.log" | cut -c1-120)"; summary_exit; fi
python3 -c 'import sys
s = bytearray(open(sys.argv[1], "rb").read()[:28]); s[12] = (s[12] & 0xE0) | 9; open(sys.argv[2], "wb").write(bytes(s))' "$B/n26_check.bin" "$B/n26_p5.bin"
NQ_LOGIC=qmrv "$B/cpu_n" 26 "$B/n26_p5.bin" /dev/null > "$LOGDIR/r26_p5_refused.log" 2>&1; rc=$?
[[ "$rc" == "4" ]] && grep -q 'record(s) of the functions 8..11' "$LOGDIR/r26_p5_refused.log" && pass "P5_kernel_refuses_a_record_of_the_functions_8_to_11 (rc 4)" || { fail "P5_gate" "rc=$rc ($(tail -1 "$LOGDIR/r26_p5_refused.log" | cut -c1-120))"; summary_exit; }
NQ_LOGIC=qmrv "$B/cpu_d" 26 "$B/n26_check.bin" /dev/null > "$LOGDIR/r26_default_refuses.log" 2>&1; rc=$?
[[ "$rc" == "3" ]] && pass "R26_default_build_refuses_N26 (rc 3: N <= 25 keeps its own binary)" || { fail "R26_default_build_refuses_N26" "rc=$rc"; summary_exit; }
NQ_LOGIC=rowscan "$B/cpu_n" 26 "$B/n26_check.bin" /dev/null > "$LOGDIR/r26_rowscan.log" 2>&1
grep -q "max_rows=19 .*rows_overflow=0 .*table_ne_masks=0 verdict=OK" "$LOGDIR/r26_rowscan.log" && pass "R26_rowscan ($(grep -o 'min_rows=[0-9]* max_rows=[0-9]* max_pos=[0-9]*' "$LOGDIR/r26_rowscan.log" | head -1))" || { fail "R26_rowscan" "$(tail -1 "$LOGDIR/r26_rowscan.log" | cut -c1-160)"; summary_exit; }
T0=$(date +%s)
P=$(( NCPU < R26N ? NCPU : R26N )); deal "$B/n26_check.bin" "$P" "$B/r26p"
info "R26" "running: the plain count and the reference ($NCPU threads each, one after the other) and the kernel's CPU harness ($P processes), $R26N records; about 25 minutes on 8 vCPU, 6 on 48"
"$B/plain_count" "$B/n26_check.plain" "$B/n26_plain.bin" > "$LOGDIR/r26_plain.log" 2>&1
"$B/ref_dfs" 26 "$B/n26_check.bin" "$B/n26_ref.bin" > "$LOGDIR/r26_ref.log" 2>&1
PL_TOT="$(field "$LOGDIR/r26_plain.log" total_sum)"
if [[ -n "$PL_TOT" && "$(stat -c %s "$B/n26_plain.bin")" -eq $(( R26N * 8 )) ]] && cmp -s "$B/n26_plain.bin" "$B/n26_ref.bin"; then pass "R26_plain_count_equals_the_reference_per_record ($R26N records, total_sum=$PL_TOT)"
else fail "R26_plain_vs_reference" "the plain count (total ${PL_TOT:-?}) and the reference (total $(field "$LOGDIR/r26_ref.log" total_sum)) differ in a record: $(cmp "$B/n26_plain.bin" "$B/n26_ref.bin" 2>&1 | head -1)"; summary_exit; fi
RPIDS=(); for ((j=0;j<P;j++)); do ( NQ_LOGIC=qmrv timeout "$CPU_TIMEOUT" "$B/cpu_n" 26 "$(printf '%s%03d.bin' "$B/r26p" "$j")" "$(printf '%s%03d.out' "$B/r26p" "$j")" > "$LOGDIR/r26_k$(printf %03d "$j").log" 2>&1 ) & RPIDS+=($!); done; wait "${RPIDS[@]}"
gather "$B/n26_k.bin" "$R26N" "$P" "$B/r26p"
REF_TOT="$(field "$LOGDIR/r26_ref.log" total_sum)"; REF_SHA16="$(sha256sum "$B/n26_ref.bin" 2>/dev/null | cut -c1-16)"
K_TRIPS="$(cat "$LOGDIR"/r26_k*.log | grep -o ' trips=[0-9]*' | cut -d= -f2 | awk '{s+=$1} END{printf "%.0f", s}')"
if [[ -n "$REF_TOT" && "$(stat -c %s "$B/n26_ref.bin")" -eq $(( R26N * 8 )) ]] && cmp -s "$B/n26_ref.bin" "$B/n26_k.bin" && grep -q 'mrv_rows=19 ' "$LOGDIR/r26_k000.log"; then
  pass "R26_kernel_N26_build_equals_the_reference_per_record ($R26N records of N = 26, 17 .. 19 rows; total_sum=$REF_TOT; results sha $REF_SHA16; trips ${K_TRIPS:-?}; $(( $(date +%s) - T0 )) s)"
else fail "R26_kernel_vs_reference" "the per-record counts differ, or a run did not finish (ref total ${REF_TOT:-?}; $(grep -h -m1 'MRV-\|OVERFLOW\|ERROR' "$LOGDIR"/r26_k*.log | head -1 | cut -c1-120)) ($LOGDIR/r26_*.log)"; summary_exit; fi
cp "$B/n26_check.bin" "$LOGDIR/n26_check.bin"; cp "$B/n26_ref.bin" "$LOGDIR/n26_check_ref.bin"
if [[ "$GPU" != "1" ]]; then info "GPU" "GPU=0: stopping before the GPU"; summary_exit; fi

apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr -d ' ' | tr '\n' ' ')"
if [[ -n "${apps// /}" ]]; then info "GPU_in_use" "compute process(es) present: $apps-- the GPU steps are NOT run. Everything up to here stands; run the script again when the GPU is free"; summary_exit; fi
NGPU="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU')"
echo "time,sm_mhz,mem_mhz,power_w,temp_c,util_pct" > "$LOGDIR/clk.tsv"
( while true; do nvidia-smi -i 0 --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader,nounits 2>/dev/null; sleep "$CLK_INTERVAL"; done ) >> "$LOGDIR/clk.tsv" 2>/dev/null &
CLK_PID=$!

banner "G: ./$PY_BIN -g 21 22   (the .py's path, the default binary; builds the N=21 / 22 inputs when they are missing)"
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
for n in 21 22 23 24 25; do INP[$n]="$(locate "${IN[$n]}")"; done
for n in 21 22; do [[ -n "${INP[$n]}" ]] && pass "input_located[N=$n] ${INP[$n]}" || { fail "input_located[N=$n]" "${IN[$n]} not found after -g"; summary_exit; }; done

banner "T / RS / SS (CPU): the N26 build against the default on N = 21 .. 25; the gate; the sorter"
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
for n in 21 22 23 24 25; do
  [[ -n "${INP[$n]}" ]] || continue
  recs=$(( $(stat -c %s "$B/slice_N$n.bin") / 28 )); td="$(grep -o ' trips=[0-9]*' "$LOGDIR/cpu_N${n}_d.log" | head -1 | cut -d= -f2)"
  if [[ -z "$td" || -z "$(stats_of "$LOGDIR/cpu_N${n}_n.log")" ]]; then
    if [[ "$n" == "21" ]]; then fail "T[N=21]_no_reading" "not finished within $CPU_TIMEOUT"; else info "T[N=$n]" "not finished within $CPU_TIMEOUT ($recs records): no reading"; fi
  elif cmp -s "$B/s${n}_d.bin" "$B/s${n}_n.bin" && [[ "$(stats_of "$LOGDIR/cpu_N${n}_d.log")" == "$(stats_of "$LOGDIR/cpu_N${n}_n.log")" ]] && grep -q 'mrv_rows=19 ' "$LOGDIR/cpu_N${n}_n.log"; then
    pass "T[N=$n] the N26 build == the default: a record's result and every counter ($recs records, trips $td$([[ "$td" == "${TRIPS[$n]}" ]] && echo " = 468's T step"))"
  else fail "T[N=$n]_N26_vs_default" "the per-record outputs or the counters differ ($LOGDIR/cpu_N${n}_*.log)"; fi
done
NQ_LOGIC=rowscan "$B/cpu_n" 21 "${INP[21]}" /dev/null > "$LOGDIR/rowscan_N21.log" 2>&1
grep -q 'table_ne_masks=0 verdict=OK' "$LOGDIR/rowscan_N21.log" && pass "RS_rowscan_N21_with_the_N26_build ($(grep -o 'records=[0-9]*' "$LOGDIR/rowscan_N21.log" | head -1), $(grep -o 'max_rows=[0-9]* max_pos=[0-9]*' "$LOGDIR/rowscan_N21.log" | head -1))" || fail "RS_rowscan_N21" "$(tail -1 "$LOGDIR/rowscan_N21.log" | cut -c1-160)"
for n in 21 22; do
  filt="${INP[$n]%.sched394f.bin}"
  if [[ -s "$filt" ]]; then
    python3 "$SORTER" sched "$filt" "$B/sorted_N$n.bin" > "$LOGDIR/ss_N$n.log" 2>&1
    cmp -s "$B/sorted_N$n.bin" "${INP[$n]}" && pass "SS[N=$n] 469_sched_sort.py == 394f's sched file, byte for byte ($(grep -o 'records=[0-9]*' "$LOGDIR/ss_N$n.log" | head -1))" || fail "SS[N=$n]" "the sorter's output differs from ${INP[$n]} ($(tail -1 "$LOGDIR/ss_N$n.log" | cut -c1-120))"
    rm -f "$B/sorted_N$n.bin"
  else info "SS[N=$n]" "the filtered file $filt is not there: left out"; fi
done
[[ "$FAIL" -gt 0 ]] && summary_exit

banner "K26 (GPU): ./$N26_BIN on the R26 records -- the reference's count for every record   (about 10 minutes: one thread a record)"
# r2: the per-record values are in the file NQ_REC_OUT names (the <out> argument is those values folded into stride slots)
env NQ_REC_OUT="$B/n26_gpu_rec.bin" CUDA_VISIBLE_DEVICES=0 NQ_MAX_BLOCKS=1120 NQ_BLOCK=64 NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 "./$N26_BIN" 26 "$B/n26_check.bin" "$B/n26_gpu.bin" "$REF_TOT" > "$LOGDIR/k26_gpu.log" 2>&1; rc=$?
cp "$B/n26_gpu_rec.bin" "$LOGDIR/n26_check_gpu_rec.bin" 2>/dev/null
if [[ "$rc" == "0" ]] && cmp -s "$B/n26_gpu_rec.bin" "$B/n26_ref.bin" && grep -q '\[gpu-run-correctness\] MATCH' "$LOGDIR/k26_gpu.log" && grep -q '\[gpu-logic\].*mrv_rows=19 ' "$LOGDIR/k26_gpu.log" && grep -q 'local_bytes_per_thread=104 ' "$LOGDIR/k26_gpu.log"; then
  pass "K26_gpu_N26_binary_equals_the_reference_and_the_plain_count_per_record ($R26N records, total_sum=$REF_TOT, 104 B; kernel_ms=$(field "$LOGDIR/k26_gpu.log" kernel_ms))"
else fail "K26_gpu_vs_reference" "rc=$rc total_sum=$(field "$LOGDIR/k26_gpu.log" total_sum) (reference $REF_TOT), or the results differ / no 19 rows / no 104 B ($LOGDIR/k26_gpu.log)"; summary_exit; fi

printf 'cell\tN\tbinary\tkernel_ms\ttotal_sum\tresults_sha\tsm_mhz\tpower_w\ttemp_c\tclk_samples\n' > "$TSV"
declare -A CMS=()
run_cell() {   # <name> <D|N>: N = 21, the binary run directly on GPU 0
  local name="$1" c="$2" n=21; local cb="${CELL_BIN[$c]}" lg="$LOGDIR/cell_${name}.log" out="/tmp/${REV}_cell_${name}_results.bin" kms tot sha rc c_sm c_pw c_tc c_n c_hist want=96; [[ "$c" == "N" ]] && want=104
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
banner "GPU: two warm-up runs (not read), then the N=21 cells D N N D   (D = the default = 468's kernel, N = ./$N26_BIN)"
run_cell W21a D; run_cell W21b D
for x in "21_D1 D" "21_N1 N" "21_N2 N" "21_D2 D"; do set -- $x; run_cell "$1" "$2"; done
[[ "$FAIL" -gt 0 ]] && summary_exit
D21="$(mean2 "${CMS[21_D1]}" "${CMS[21_D2]}")"; N21="$(mean2 "${CMS[21_N1]}" "${CMS[21_N2]}")"; R21="$(ratio "$N21" "$D21")"
info "N21" "D $D21 ms (the two: ${CMS[21_D1]}, ${CMS[21_D2]}; the warm-ups ${CMS[W21a]}, ${CMS[W21b]})   N $N21 ms (the two: ${CMS[21_N1]}, ${CMS[21_N2]})"
info "N21_N26_over_default" "$R21   (the same instructions; a thread's block 104 B for 96 B)"
if band "$R21" 0.99 1.02; then pass "P_N21_cells_in_band ($R21, registered 0.99 .. 1.02)"; else info "P_N21_cells_outside_statement" "$R21 (registered 0.99 .. 1.02)"; fi
kill "$CLK_PID" 2>/dev/null; wait "$CLK_PID" 2>/dev/null || true; CLK_PID=""

banner "C22: bash $RUNNER -- N=22 in 4 chunks on $NGPU GPU(s) with ./$N26_BIN"
N=22 INPUT="${INP[22]}" CHUNKS=4 ORACLE="${ORACLE[22]}" REF_SHA="${GSHA[22]}" CU_BIN="./$N26_BIN" LOGDIR="$LOGDIR/run22" bash "$RUNNER" > "$LOGDIR/c22_stdout.log" 2>&1; rc=$?
grep -E '^\[chunk-done\]|TIMING|^FAIL' "$LOGDIR/c22_stdout.log" | sed 's/^/      /' | cut -c1-200
C22MS="$(grep -o 'sum_kernel_ms=[0-9.]*' "$LOGDIR/c22_stdout.log" | head -1 | cut -d= -f2)"
if [[ "$rc" == "0" ]] && grep -q 'oracle_MATCH (the sum over the joined results)' "$LOGDIR/c22_stdout.log" && grep -q 'results_are_the_single_run_s' "$LOGDIR/c22_stdout.log"; then
  pass "C22_chunked_run [N=22, 4 chunks, $NGPU GPU(s), ./$N26_BIN] the oracle, and the joined results are the single run's results.bin; sum of the chunks' kernel_ms $C22MS = $(ratio "${C22MS:-0}" "${GMS[22]}") x the single run of the default (${GMS[22]})"
else fail "C22_chunked_run" "rc=$rc ($(grep -E '^FAIL' "$LOGDIR/c22_stdout.log" | head -2 | tr '\n' ' ' | cut -c1-200); $LOGDIR/c22_stdout.log)"; fi

banner "Verdict   (line: all HARD and N26 / default <= $LINE in the N=21 cells)"
PROJ="$(awk -v r="$R21" 'BEGIN{printf "%.0f", 126647104 * 22317699616364044 / 2207893435808352 * r / 3.6e6}')"
info "N26_projection" "N=25 took 126,647,104 ms on NQ_CRunner (17.43 M solutions a ms); N=26 has 10.108 x the solutions; x $R21 for the block: about $PROJ GPU-hours = $(awk -v h="$PROJ" 'BEGIN{printf "%.1f", h/24}') days on 1 GPU, $(awk -v h="$PROJ" -v g="$NGPU" 'BEGIN{printf "%.1f", h/24/g}') days on the $NGPU GPU(s) here (GPU 0 here ran N=21 at $(ratio "${GMS[21]}" "${PROD[21]}") x NQ_CRunner's time)"
if [[ "$FAIL" -eq 0 ]] && le "$R21" "$LINE"; then info "RULE_MET" "N = 26 runs with ./$N26_BIN. Next: bash 469_build_input26.sh, then bash 469_run26.sh"
elif [[ "$FAIL" -eq 0 ]]; then info "RULE_NOT_MET" "the cells read $R21 > $LINE: look at the block before the long run"
else info "RULE_NOT_MET" "a HARD check failed"; fi
summary_exit
