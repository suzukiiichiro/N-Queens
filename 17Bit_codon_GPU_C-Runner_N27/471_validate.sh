#!/usr/bin/env bash
# 471_validate.sh -- one launch a GPU: can the results be saved while the kernel runs, and can a run go on from such a save?
#
# WHAT 471 IS. The kernels are 470's (the three SASS shas are gates here). New is host code of the GPU program:
#   NQ_SNAP_OUT / NQ_SNAP_SEC  the per-record results are copied off the device while the kernel runs and written to a file;
#   SIGTERM / SIGINT           one more snapshot, then return code 5;
#   NQ_SNAP_IN                 the records a snapshot has are not run again.
#   471_run27.sh uses the three: one chunk a GPU, STOP and RESUME at any time.
#
# WHAT THE MACHINE MUST ANSWER (not knowable off it; the host code itself ran off the machine against a stand-in runtime):
#   Q1  does the copy go through WHILE the kernel runs?          -> the S cells and X22: snapshots with a rising count of records
#   Q2  does it move the kernel's time?                          -> the N=21 cells D S S D (S: a snapshot every 2 s, each with a
#                                                                   512 MB copy = more than a quarter of N = 27's records)
#   Q3  are the values of a snapshot whole (never half written)? -> X22: every non-zero value of every snapshot = the final value
#   Q4  stop, restart, crash, restart: the same per-record results? -> X22 (two stops), K22 (kill -9), RUN22 (the runner)
#
# STEPS
#   static -> nvcc x3 (S9 / S11 / S12: the SASS of 470) -> gcc: the map / merge functions alone -> codon
#   G    ./471Py_kernel_maxd16_final -g 21 22 (the .py's path, the default binary)
#   cells N=21: W W D S S D  (D = plain, S = snapshots every 2 s + 512 MB)
#   P22  ./471_kernel_n27, N=22, plain, with the per-record results: the reference (oracle, the single run's sha 756cffdf)
#   X22  the same with a snapshot every 10 s; SIGTERM at 60 s; from the snapshot; SIGTERM at 50 s; from the snapshot to the end
#   K22  the same, kill -9 at 45 s (no last snapshot), from the snapshot to the end
#   R22  a snapshot of another input is refused
#   RUN22  471_run27.sh on the N=22 input: STOP at 70 s, RESUME to the end
#
#   HARD: everything but the readings of time.
#   REGISTERED: S / D in the N=21 cells 0.99 .. 1.01. Outside: INFO.
#   LINE (set before the run): all HARD, and one snapshot costs <= 1.8 s of kernel time (0.1 % at one per 30 minutes)
#        -> N = 27 runs with 471_run27.sh: one launch a GPU, a snapshot every 30 minutes.
#   If Q1 is "no" (the copy waits for the kernel's end) the script says so and stops: the design must change, nothing else is run.
#   If a GPU is in use, the script stops before the GPU steps without a failure.
#
# Run:  bash 471_validate.sh 2>&1 | tee 471_validate_stdout.log        (NQ_CRunner: about 30 minutes)
set -u
REV=471
CU_SRC="${REV}_kernel_maxd16.cu"; PY_SRC="${REV}Py_kernel_maxd16_final.py"; CU_BIN="${REV}_kernel_maxd16"; N26_BIN="${REV}_kernel_n26"; N27_BIN="${REV}_kernel_n27"; PY_BIN="${REV}Py_kernel_maxd16_final"
RUNNER="${REV}_run27.sh"; SORTER="470_sched_sort.py"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"; CUOBJDUMP="${CUOBJDUMP:-/usr/local/cuda/bin/cuobjdump}"; CODON="${CODON:-codon}"; ARCH="${ARCH:-sm_86}"
GPU="${GPU:-1}"; SASS_CHECK="${SASS_CHECK:-1}"; CLK_INTERVAL="${CLK_INTERVAL:-2}"
SNAP21="${SNAP21:-2}"; SNAP22="${SNAP22:-10}"; TEST_MB="${TEST_MB:-512}"; COST_LINE_S="${COST_LINE_S:-1.8}"
STOP1="${STOP1:-60}"; STOP2="${STOP2:-50}"; KILL9="${KILL9:-45}"; RUNSTOP="${RUNSTOP:-70}"          # seconds after the first snapshot of the run (the env overrides are for trials off the machine)
N26_FLAGS="-DQMRV_N26=1"; N27_FLAGS="-DQMRV_N27=1"
QMRV_SHA_D=de5a076e63289e1c; QMRV_REAL_D=616; PP_SHA_D=b92451e82687d6c4          # 468's kernel
QMRV_SHA_S=e114f6f974d1d1f6; QMRV_REAL_S=616; PP_SHA_S=bd50cbe2c98b591a          # the N26 build = 469's
QMRV_SHA_N=a69a66194b3ddd41; QMRV_REAL_N=616; PP_SHA_N=577ffde0343a943c          # the N27 build = 470's
declare -A IN=([21]="constellations_N21_6.bin.soa_ref_361.bin.maxd14only_363.bin.sched394f.bin" [22]="constellations_N22_7.bin.soa_ref_361.bin.maxd14only_363.bin.sched394f.bin")
declare -A ORACLE=([21]="${ORACLE21:-314666222712}" [22]="${ORACLE22:-2691008701644}")   # the env overrides are for trials of the script off the machine
declare -A PROD=([21]=20424.611 [22]=173459.422)                                  # 468's
declare -A BINSHA=([21]="${BINSHA21:-aaee8e89}" [22]="${BINSHA22:-756cffdf}")
C22_470=175510.0                                                                  # 470's C22: ./470_kernel_n27 on N=22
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
lastfield() { grep "$2" "$1" 2>/dev/null | tail -1 | grep -o "$3=[0-9.]*" | cut -d= -f2; }
hms() { awk -v k="${1:-0}" 'BEGIN{printf "%d:%02d:%04.1f", int(k/3600000), int(k/60000)%60, (k/1000)%60}'; }
locate() { for d in . ../15Bit_codon_GPU_C-Runner; do [[ -s "$d/$1" ]] && { echo "$d/$1"; return; }; done; }
summary_exit() {
  [[ -n "${CLK_PID:-}" ]] && kill "$CLK_PID" 2>/dev/null
  if [[ -d "$LOGDIR" ]]; then
    { echo "=== $REV env (post) $(date -Is) ==="; nvidia-smi 2>&1; } > "$LOGDIR/99_env_post.txt" 2>&1
    for d in "$LOGDIR/bins" "$LOGDIR/run22/bins" "$LOGDIR/run22/tmp" "$LOGDIR/run22/lock"; do [[ -d "$d" ]] && rm -rf "$d"; done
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
# snap_check <ref per-record> <snapshot file ...>: prints "files nonzero_first nonzero_last wrong rising" (wrong = non-zero values that are not the reference's)
snap_check() { python3 - "$@" <<'PYEOF'
import sys, array
r = array.array('Q'); r.frombytes(open(sys.argv[1], 'rb').read())
wrong = 0; counts = []
for f in sys.argv[2:]:
    a = array.array('Q'); b = open(f, 'rb').read()
    if len(b) != len(r) * 8: wrong += 1; counts.append(-1); continue
    a.frombytes(b); counts.append(sum(1 for x in a if x)); wrong += sum(1 for x, y in zip(a, r) if x and x != y)
rising = int(all(counts[i] <= counts[i + 1] for i in range(len(counts) - 1)))
print(len(counts), counts[0] if counts else -1, counts[-1] if counts else -1, wrong, rising)
PYEOF
}
# snap_lines <log>: "count first_nonzero last_nonzero of rising max_copy_s max_write_s" over the [gpu-snap] lines of a log
snap_lines() { awk '/^\[gpu-snap\] n=/{for(i=1;i<=NF;i++){split($i,q,"="); v[q[1]]=q[2]} n++; if(n==1)f=v["nonzero"]; if(n>1 && v["nonzero"]+0<l+0)bad=1; l=v["nonzero"]; of=v["of"]; if(v["copy_s"]>mc)mc=v["copy_s"]; if(v["write_s"]>mw)mw=v["write_s"]} END{printf "%d %d %d %d %d %.3f %.3f\n", n, f, l, of, !bad, mc, mw}' "$1"; }
wait_line() { local i; for ((i=0;i<$3*5;i++)); do grep -q "$2" "$1" 2>/dev/null && return 0; sleep 0.2; done; return 1; }   # <log> <pattern> <seconds>
gpu_free_wait() { local i; for ((i=0;i<60;i++)); do [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' \n')" ]] && return 0; sleep 0.5; done; return 1; }

banner "471: static   (line, set before the run: all HARD and one snapshot <= ${COST_LINE_S} s of kernel time)"
for f in "$CU_SRC" "$PY_SRC" "$RUNNER" "$SORTER" rev386_validation_helpers.py; do [[ -s "$f" ]] && pass "file_present[$f]" || { fail "file_present[$f]" "missing"; summary_exit; }; done
grep -q '^REV_TAG:str="471"' "$PY_SRC" && pass "source_rev_tag_is_471" || fail "source_rev_tag_is_471" "REV_TAG is not 471"
grep -q 'CRunnerEntry(17,"./471_kernel_maxd16","NQ_BLOCK=64 NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 "' "$PY_SRC" && grep -q 'CRunnerEntry(18,"./471_kernel_n26","NQ_BLOCK=64 NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 "' "$PY_SRC" && grep -q 'CRunnerEntry(19,"./471_kernel_n27","NQ_BLOCK=64 NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 "' "$PY_SRC" && pass "py_runs_the_three_471_binaries (depth <= 17, 18, 19)" || fail "py_binaries" "the table does not name ./471_kernel_maxd16, ./471_kernel_n26 and ./471_kernel_n27"
grep -q 'kernel_qmrv_gpu<<<grid, block, 0, snap_kstream>>>(' "$CU_SRC" && grep -q 'cudaStream_t snap_kstream = 0;' "$CU_SRC" && pass "cu_launch_on_the_default_stream_without_snapshots (snap_kstream = 0 unless NQ_SNAP_OUT)" || fail "cu_launch" "the launch line is not the expected one"
ppsha() { gcc -E -P -x c "$@" "$CU_SRC" 2>/dev/null | awk '/^static uint64_t process_queue_mrv\(/{f=1} f{print} f&&/^}/{exit}' | sha256sum | cut -c1-16; }
P_D="$(ppsha)"; P_S="$(ppsha $N26_FLAGS)"; P_N="$(ppsha $N27_FLAGS)"
[[ "$P_D" == "$PP_SHA_D" && "$P_S" == "$PP_SHA_S" && "$P_N" == "$PP_SHA_N" ]] && pass "kernel_text_is_470s (process_queue_mrv after the preprocessor: $P_D / $P_S / $P_N)" || fail "kernel_text" "$P_D / $P_S / $P_N, 470's are $PP_SHA_D / $PP_SHA_S / $PP_SHA_N"
bash -n "$RUNNER" && grep -q '^REV="471"' "$RUNNER" && grep -q 'NQ_SNAP_IN=\$snap' "$RUNNER" && pass "runner_static ($RUNNER: syntax, snapshots, restart from one)" || fail "runner_static" "$RUNNER"
declare -A INP=()
for n in 21 22; do INP[$n]="$(locate "${IN[$n]}")"; done
[[ "$FAIL" -gt 0 ]] && summary_exit
mkdir -p "$LOGDIR/sass" "$LOGDIR/bins"; pass "logdir_created[$LOGDIR]"; B="$LOGDIR/bins"
{ echo "=== $REV env (pre) $(date -Is) ==="; nvidia-smi 2>&1; "$NVCC" --version 2>&1; gcc --version 2>&1 | head -1; nproc; free -g; df -h .; } > "$LOGDIR/00_env_pre.txt" 2>&1

banner "Building"
frame_of() { grep -A2 'Function properties for _Z15kernel_qmrv_gpu' "$1" | tr '\n' ' ' | grep -o '[0-9]* bytes stack frame, [0-9]* bytes spill stores.*Used [0-9]* registers' | sed 's/, [0-9]* bytes spill loads ptxas info *: /, /'; }
declare -A CELL_BIN=([D]="$CU_BIN" [S]="$N26_BIN" [N]="$N27_BIN"); declare -A CELL_FLAGS=([D]="" [S]="$N26_FLAGS" [N]="$N27_FLAGS"); declare -A C_SHA=(); declare -A C_REAL=(); declare -A C_FR=()
for c in D S N; do
  cb="${CELL_BIN[$c]}"; rm -f "$cb"; "$NVCC" -O3 -arch="$ARCH" -lineinfo -Xptxas -v ${CELL_FLAGS[$c]} -o "$cb" "$CU_SRC" -lcuda -lpthread > "$LOGDIR/05_nvcc_${REV}_${c}.log" 2>&1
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
  if [[ "${C_SHA[N]}" == "$QMRV_SHA_N" && "${C_REAL[N]}" == "$QMRV_REAL_N" && "${C_FR[N]}" == "112 bytes stack frame"*"Used 48 registers" ]]; then pass "S12_N27_build_is_470s_kernel (sha ${C_SHA[N]}, real ${C_REAL[N]}; ${C_FR[N]})"
  else fail "S12_N27_build_differs_from_470" "sha ${C_SHA[N]} real ${C_REAL[N]} (${C_FR[N]}); 470 is $QMRV_SHA_N / $QMRV_REAL_N, 112 B, 48 registers"; summary_exit; fi
fi
# the two functions of the restart (which records to run, where their results go), alone, against 2,000 random cases
{ echo '#include <stdio.h>'; echo '#include <stdlib.h>'; echo '#include <stdint.h>'; echo '#include <string.h>'
  awk '/471-PURE-BEGIN/{f=1;next} /471-PURE-END/{f=0} f' "$CU_SRC"
  cat <<'CEOF'
int main(void) {
    int bad = 0; srand(471);
    for (int t = 0; t < 2000; t++) {
        int64_t m = 1 + rand() % 300;
        uint64_t *truth = malloc(m * 8), *base = malloc(m * 8), *out = malloc(m * 8), *in = malloc(m * 8);
        for (int64_t i = 0; i < m; i++) { truth[i] = (rand() % 7 == 0) ? 0 : (uint64_t)rand() * 8 + 8; base[i] = (rand() % 100 < (t % 101)) ? truth[i] : 0; in[i] = 1000 + i; }
        if (t == 0) for (int64_t i = 0; i < m; i++) base[i] = truth[i] = 5;
        int64_t *map; int64_t n = snap471_build_map(base, m, &map), zeros = 0;
        for (int64_t i = 0; i < m; i++) zeros += base[i] == 0;
        if (n != (zeros ? zeros : 1)) bad++;
        for (int64_t j = 0; j < n; j++) { if (map[j] < j) bad++; in[j] = in[map[j]]; }
        for (int64_t j = 0; j < n; j++) if (in[j] != (uint64_t)(1000 + map[j])) bad++;
        for (int64_t j = 1; j < n; j++) if (map[j] <= map[j - 1]) bad++;
        uint64_t *run = malloc(n * 8); for (int64_t j = 0; j < n; j++) run[j] = truth[map[j]];
        snap471_merge_into(out, base, map, run, n, m);
        if (memcmp(out, truth, m * 8)) bad++;
        free(truth); free(base); free(out); free(map); free(in); free(run);
    }
    uint32_t w[3] = {1, 2, 3}; uint64_t h = snap471_hash_words(0xcbf29ce484222325ULL, w, 3);
    printf("cases=2000 bad=%d hash=%016llx\n", bad, (unsigned long long)h); return bad != 0;
}
CEOF
} > "$B/pure_test.c"
gcc -O2 -o "$B/pure_test" "$B/pure_test.c" > "$LOGDIR/07_gcc.log" 2>&1 && PT="$("$B/pure_test")"; echo "${PT:-}" > "$LOGDIR/08_pure_test.txt"
[[ "${PT:-}" == "cases=2000 bad=0 hash=d0aa6218672cf5ab" ]] && pass "restart_functions_alone ($PT)" || { fail "restart_functions" "${PT:-did not build: $(head -2 "$LOGDIR/07_gcc.log")}"; summary_exit; }
rm -f "$PY_BIN"; "$CODON" build -release "$PY_SRC" > "$LOGDIR/06_codon_${REV}.log" 2>&1
[[ -x "$PY_BIN" ]] && pass "codon_build[$PY_BIN]" || { fail "codon_build" "$(tail -2 "$LOGDIR/06_codon_${REV}.log")"; summary_exit; }
if [[ "$GPU" != "1" ]]; then info "GPU" "GPU=0: stopping before the GPU"; summary_exit; fi

apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr -d ' ' | tr '\n' ' ')"
if [[ -n "${apps// /}" ]]; then info "GPU_in_use" "compute process(es) present: $apps-- the GPU steps are NOT run. Everything up to here stands; run the script again when the GPU is free"; summary_exit; fi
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
env -u NQ_REC_OUT -u NQ_MAX_BLOCKS -u NQ_BLOCK -u NQ_LOGIC -u NQ_SNAP_OUT -u NQ_SNAP_IN -u NQ_SNAP_SEC CUDA_VISIBLE_DEVICES=0 "./$PY_BIN" -g 21 22 > "$LOGDIR/g_stdout.log" 2>&1; G_RC=$?
cp -rp "$CL" "$LOGDIR/" 2>/dev/null || true
grep -E '^ *2[0-9]:' "$LOGDIR/g_stdout.log" | sed 's/^/      /'
declare -A GMS=(); declare -A GSHA=()
for n in 21 22; do
  lg="$CL/crunner_${CU_BIN}_N${n}.log"; kms="$(field "$lg" kernel_ms)"; tot="$(field "$lg" total_sum)"
  out="$(ls -t "/tmp/crunner_N${n}_results_reordered.bin" "/tmp/crunner_N${n}_results.bin" 2>/dev/null | head -1)"; sha="-"
  [[ -n "$out" && "$out" -nt "$LOGDIR/.g_start" ]] && sha="$(sha256sum "$out" | cut -c1-16)"
  read -r c_sm c_pw c_tc c_n c_hist <<< "$(clk_stat "$LOGDIR/clk.tsv" "$(stat -c %Y "$lg" 2>/dev/null || echo 0)" "${kms:-0}")"
  if [[ "$G_RC" == "0" && -n "$kms" && "$tot" == "${ORACLE[$n]}" && "$sha" == "${BINSHA[$n]}"* ]] && grep -q '\[gpu-run-correctness\] MATCH' "$lg" && grep -q "\[gpu-logic\].*logic=qmrv.*qmrv_jmp=1" "$lg" && grep -q 'local_bytes_per_thread=96 ' "$lg" && ! grep -q 'gpu-snap' "$lg"; then
    GMS[$n]="$kms"; GSHA[$n]="$sha"
    pass "G$n [-g, ./$CU_BIN] kernel_ms=$kms ($(hms "$kms")) total_sum=$tot MATCH, results.bin ${BINSHA[$n]}, 96 B, no snapshot code ran = $(ratio "$kms" "${PROD[$n]}") x 468's ${PROD[$n]} (SM $c_sm MHz: $c_hist; $c_pw W, $c_tc C)"
  else fail "G$n" "rc=$G_RC total_sum=${tot:-?} kernel_ms=${kms:-?} results sha $sha (expected ${BINSHA[$n]}), or no MATCH / qmrv / 96 B ($lg)"; fi
done
[[ "$FAIL" -gt 0 ]] && summary_exit
for n in 21 22; do INP[$n]="$(locate "${IN[$n]}")"; [[ -s "${INP[$n]}" ]] || { fail "input_N$n" "${IN[$n]} not found after -g"; summary_exit; }; done
REC22=$(( $(stat -Lc %s "${INP[22]}") / 28 ))

printf 'cell\tN\tbinary\tkernel_ms\ttotal_sum\tresults_sha\tsnapshots\tsm_mhz\tpower_w\ttemp_c\tclk_samples\n' > "$TSV"
declare -A CMS=(); declare -A CSN=()
run_cell() {   # <name> <D|S>: N = 21, the default binary run directly on GPU 0; S = with snapshots
  local name="$1" c="$2" n=21; local lg="$LOGDIR/cell_${name}.log" out="/tmp/${REV}_cell_${name}_results.bin" sf="$B/cell_${name}_snap.bin" kms tot sha rc c_sm c_pw c_tc c_n c_hist sn sf1 sl sof srise smc smw
  rm -f "$out" "$sf" "$sf.info"; declare -a SE=(); [[ "$c" == "S" ]] && SE=("NQ_SNAP_OUT=$sf" "NQ_SNAP_SEC=$SNAP21" "NQ_SNAP_TEST_MB=$TEST_MB")
  env -u NQ_REC_OUT -u NQ_SNAP_OUT -u NQ_SNAP_IN -u NQ_SNAP_SEC -u NQ_SNAP_TEST_MB "${SE[@]}" CUDA_VISIBLE_DEVICES=0 NQ_MAX_BLOCKS=1120 NQ_BLOCK=64 NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 "./$CU_BIN" "$n" "${INP[$n]}" "$out" "${ORACLE[$n]}" > "$lg" 2>&1; rc=$?
  kms="$(field "$lg" kernel_ms)"; tot="$(field "$lg" total_sum)"; sha="-"; [[ -s "$out" ]] && sha="$(sha256sum "$out" | cut -c1-16)"; rm -f "$out"
  read -r c_sm c_pw c_tc c_n c_hist <<< "$(clk_stat "$LOGDIR/clk.tsv" "$(stat -c %Y "$lg")" "${kms:-0}")"
  read -r sn sf1 sl sof srise smc smw <<< "$(snap_lines "$lg")"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$name" "$n" "$CU_BIN" "${kms:-?}" "${tot:-?}" "$sha" "$sn" "$c_sm" "$c_pw" "$c_tc" "$c_n" >> "$TSV"
  if [[ "$rc" == "0" && -n "$kms" && "$tot" == "${ORACLE[$n]}" && "$sha" == "${GSHA[$n]}" ]] && grep -q '\[gpu-run-correctness\] MATCH' "$lg" && grep -q '\[gpu-config\] BLOCK=64 MAX_BLOCKS=1120 ' "$lg"; then
    CMS[$name]="$kms"; CSN[$name]="$sn"
    if [[ "$c" == "S" ]]; then pass "cell_${name} [N=$n, snapshots every ${SNAP21} s + ${TEST_MB} MB] kernel_ms=$kms MATCH, the -g run's results.bin; $sn snapshots, records done $sf1 -> $sl of $sof, longest copy $smc s, write $smw s (SM $c_sm MHz: $c_hist; $c_pw W)"
      if [[ "$sn" -ge 3 && "$srise" == "1" && "$sf1" -lt "$sof" && "$sf1" -lt "$sl" ]]; then pass "Q1_${name}: the copy goes through while the kernel runs ($sn snapshots, the count of finished records rises $sf1 -> $sl)"
      else fail "Q1_${name}_the_copy_waits_for_the_kernel" "$sn snapshots, records done $sf1 -> $sl of $sof: the snapshots did not come during the run. THE DESIGN MUST CHANGE (see $lg)"; summary_exit; fi
    else [[ "$sn" == "0" ]] && pass "cell_${name} [N=$n, plain] kernel_ms=$kms ($(hms "$kms")) MATCH, the -g run's results.bin (SM $c_sm MHz: $c_hist; $c_pw W, $c_tc C)" || fail "cell_${name}" "a plain run wrote snapshot lines"; fi
  else fail "cell_${name}" "rc=$rc total_sum=${tot:-?} kernel_ms=${kms:-?} results sha ${sha} (the -g run's ${GSHA[$n]}), or no MATCH / 64x1120 ($lg)"; fi
}
mean2() { awk -v a="${1:-0}" -v b="${2:-0}" 'BEGIN{printf "%.3f", (a+b)/2}'; }
banner "GPU: two warm-up runs (not read), then the N=21 cells D S S D   (S = a snapshot every ${SNAP21} s, each with a ${TEST_MB} MB copy)"
run_cell W21a D; run_cell W21b D
run_cell D1 D; run_cell S1 S; run_cell S2 S; run_cell D2 D
[[ "$FAIL" -gt 0 ]] && summary_exit
DM="$(mean2 "${CMS[D1]}" "${CMS[D2]}")"; SM="$(mean2 "${CMS[S1]}" "${CMS[S2]}")"; SD="$(ratio "$SM" "$DM")"; SNM="$(mean2 "${CSN[S1]}" "${CSN[S2]}")"
COST="$(awk -v s="$SM" -v d="$DM" -v n="$SNM" 'BEGIN{ if (n+0 == 0) print "nan"; else printf "%.3f", (s - d) / n / 1000 }')"
info "Q2_cells" "D $DM ms (D1 ${CMS[D1]}, D2 ${CMS[D2]}; D2/D1 $(ratio "${CMS[D2]}" "${CMS[D1]}")), S $SM ms (S1 ${CMS[S1]}, S2 ${CMS[S2]}), S / D = $SD with $SNM snapshots a run: one snapshot costs $COST s of kernel time"
band "$SD" 0.99 1.01 && info "Q2_registered" "S / D = $SD is inside 0.99 .. 1.01" || info "Q2_registered" "S / D = $SD is OUTSIDE 0.99 .. 1.01"

banner "P22: ./$N27_BIN, N=22, plain, with the per-record results (the reference of the steps below)"
run22() {   # <log> <per-record out> <extra env ...>: one start of ./$N27_BIN on the N=22 input, in the background; RUN22_PID is its pid
  local lg="$1" rec="$2"; shift 2
  env -u NQ_SNAP_OUT -u NQ_SNAP_IN -u NQ_SNAP_SEC -u NQ_SNAP_TEST_MB "$@" NQ_REC_OUT="$rec" CUDA_VISIBLE_DEVICES=0 NQ_MAX_BLOCKS=1120 NQ_BLOCK=64 NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 "./$N27_BIN" 22 "${INP[22]}" "$B/fold22.bin" "${ORACLE[22]}" > "$lg" 2>&1 &
  RUN22_PID=$!
}
REF="$B/ref22_rec.bin"; rm -f "$REF" "$B/fold22.bin"
run22 "$LOGDIR/p22.log" "$REF"; wait "$RUN22_PID"; rc=$?
P22="$(field "$LOGDIR/p22.log" kernel_ms)"; tot="$(field "$LOGDIR/p22.log" total_sum)"; sha="$(sha256sum "$B/fold22.bin" 2>/dev/null | cut -c1-16)"
if [[ "$rc" == "0" && "$tot" == "${ORACLE[22]}" && "$sha" == "${BINSHA[22]}"* && "$(stat -c %s "$REF" 2>/dev/null || echo 0)" -eq $(( REC22 * 8 )) ]] && grep -q '\[gpu-run-correctness\] MATCH' "$LOGDIR/p22.log" && grep -q 'local_bytes_per_thread=112 ' "$LOGDIR/p22.log"; then
  pass "P22 [./$N27_BIN, 112 B, plain] kernel_ms=$P22 ($(hms "$P22")) total_sum=$tot MATCH, results.bin ${BINSHA[22]} = $(ratio "$P22" "$C22_470") x 470's C22 $C22_470"
else fail "P22" "rc=$rc total_sum=${tot:-?} sha ${sha:-?} ($LOGDIR/p22.log)"; summary_exit; fi
ZER="$(python3 -c 'import sys, array
a = array.array("Q"); a.frombytes(open(sys.argv[1], "rb").read()); print(sum(1 for x in a if x == 0))' "$REF")"
info "zero_records_N22" "$ZER of $REC22 records have the count 0 ($(awk -v z="$ZER" -v r="$REC22" 'BEGIN{printf "%.3f", 100*z/r}') %): a restart runs these again, done or not (they cannot be told from records in flight)"
for f in 469_run_N26_x064_*/bins/N26_results_per_record.bin ../*/469_run_N26_x064_*/bins/N26_results_per_record.bin; do [[ -s "$f" ]] || continue
  info "zero_records_N26" "$(python3 -c 'import sys, array
z = n = 0
with open(sys.argv[1], "rb") as f:
    while True:
        b = f.read(8 << 20)
        if not b: break
        a = array.array("Q"); a.frombytes(b); n += len(a); z += sum(1 for x in a if x == 0)
print("%d of %d records have the count 0 (%.3f %%)" % (z, n, 100.0 * z / n))' "$f") ($f)"; break; done

banner "X22: a snapshot every ${SNAP22} s (+ ${TEST_MB} MB); SIGTERM ${STOP1} s after the first snapshot; from the snapshot; SIGTERM after ${STOP2} s; from the snapshot to the end"
SNAPF="$B/x22_snap.bin"; CP="$B/x22_copies"; mkdir -p "$CP"; rm -f "$SNAPF" "$SNAPF.info"
copier() {   # copies the snapshot file aside each time it changes (for Q3), until $CP/.stop exists
  local last="" cur i=0; while [[ ! -e "$CP/.stop" ]]; do cur="$(stat -c %y "$SNAPF" 2>/dev/null)"; if [[ -n "$cur" && "$cur" != "$last" ]]; then i=$((i+1)); cp "$SNAPF" "$(printf '%s/s%03d.bin' "$CP" "$i")" 2>/dev/null; last="$cur"; fi; sleep 0.5; done; }
copier & COPIER_PID=$!
XSUM=0; XOK=1
stop_run() {   # <log> <seconds after the first snapshot> <signal>
  wait_line "$1" '^\[gpu-snap\] n=1 ' 120 || return 1; sleep "$2"; kill "-$3" "$RUN22_PID" 2>/dev/null; wait "$RUN22_PID" 2>/dev/null; return $?; }
run22 "$LOGDIR/x22_1.log" "$B/x22_rec.bin" NQ_SNAP_OUT="$SNAPF" NQ_SNAP_SEC="$SNAP22" NQ_SNAP_TEST_MB="$TEST_MB"; stop_run "$LOGDIR/x22_1.log" "$STOP1" TERM; rc1=$?
a1="$(lastfield "$LOGDIR/x22_1.log" 'gpu-snap-stop' at_s)"
[[ "$rc1" == "5" ]] && grep -q '\[gpu-snap-stop\] signal=15 last_snapshot=written' "$LOGDIR/x22_1.log" && [[ ! -e "$B/x22_rec.bin" ]] && pass "X22_stop_1 (return code 5 at ${a1} s of the kernel, the last snapshot written, no results file)" || { fail "X22_stop_1" "rc=$rc1 ($LOGDIR/x22_1.log: $(tail -1 "$LOGDIR/x22_1.log" | cut -c1-100))"; XOK=0; }
gpu_free_wait
if [[ "$XOK" == "1" ]]; then
  run22 "$LOGDIR/x22_2.log" "$B/x22_rec.bin" NQ_SNAP_IN="$SNAPF" NQ_SNAP_OUT="$SNAPF" NQ_SNAP_SEC="$SNAP22" NQ_SNAP_TEST_MB="$TEST_MB"; stop_run "$LOGDIR/x22_2.log" "$STOP2" TERM; rc2=$?
  a2="$(lastfield "$LOGDIR/x22_2.log" 'gpu-snap-stop' at_s)"; d2="$(lastfield "$LOGDIR/x22_2.log" 'gpu-snap-in\]' done)"; t2="$(lastfield "$LOGDIR/x22_2.log" 'gpu-snap-in\]' to_run)"
  [[ "$rc2" == "5" && -n "$d2" && "$d2" -gt 0 ]] && grep -q '\[gpu-snap-stop\] signal=15 last_snapshot=written' "$LOGDIR/x22_2.log" && pass "X22_restart_1_and_stop_2 (started with $d2 records done, $t2 to run; return code 5 at ${a2} s)" || { fail "X22_stop_2" "rc=$rc2 done=${d2:-?} ($LOGDIR/x22_2.log: $(tail -1 "$LOGDIR/x22_2.log" | cut -c1-100))"; XOK=0; }
  gpu_free_wait
fi
if [[ "$XOK" == "1" ]]; then
  run22 "$LOGDIR/x22_3.log" "$B/x22_rec.bin" NQ_SNAP_IN="$SNAPF" NQ_SNAP_OUT="$SNAPF" NQ_SNAP_SEC="$SNAP22" NQ_SNAP_TEST_MB="$TEST_MB"; wait "$RUN22_PID"; rc3=$?
  k3="$(field "$LOGDIR/x22_3.log" kernel_ms)"; tot="$(field "$LOGDIR/x22_3.log" total_sum)"; sha="$(sha256sum "$B/fold22.bin" 2>/dev/null | cut -c1-16)"; d3="$(lastfield "$LOGDIR/x22_3.log" 'gpu-snap-in\]' done)"
  if [[ "$rc3" == "0" && "$tot" == "${ORACLE[22]}" && "$sha" == "${BINSHA[22]}"* ]] && grep -q '\[gpu-run-correctness\] MATCH' "$LOGDIR/x22_3.log" && cmp -s "$B/x22_rec.bin" "$REF"; then
    pass "Q4_X22: after two stops the per-record results are the plain run's, byte for byte (started with $d3 done; total_sum=$tot MATCH, results.bin ${BINSHA[22]})"
    XSUM="$(awk -v a="$a1" -v b="$a2" -v c="$k3" 'BEGIN{printf "%.1f", (a + b) * 1000 + c}')"
    info "X22_time" "kernel time over the three starts $XSUM ms (${a1} s + ${a2} s + $k3 ms) = $(ratio "$XSUM" "$P22") x the plain run's $P22: what two stops cost (records in flight are run again; N=22's records are short)"
  else fail "Q4_X22" "rc=$rc3 total_sum=${tot:-?} sha ${sha:-?}, per-record $(cmp -s "$B/x22_rec.bin" "$REF" && echo equal || echo DIFFERENT) ($LOGDIR/x22_3.log)"; fi
fi
touch "$CP/.stop"; wait "$COPIER_PID" 2>/dev/null
if ls "$CP"/s*.bin > /dev/null 2>&1; then
  read -r cn cf cl cw cr <<< "$(snap_check "$REF" "$CP"/s*.bin)"
  [[ "$cw" == "0" && "$cr" == "1" && "$cn" -ge 6 ]] && pass "Q3_X22: $cn snapshots copied aside during the three starts: every non-zero value is the final value (records done $cf -> $cl of $REC22, never falling)" || fail "Q3_X22" "$cn snapshots, wrong values $cw, rising=$cr (records done $cf -> $cl)"
else fail "Q3_X22" "no snapshot was copied aside"; fi
read -r sn sf1 sl sof srise smc smw <<< "$(snap_lines "$LOGDIR/x22_1.log")"
[[ "$sn" -ge 3 && "$srise" == "1" && "$sf1" -lt "$sl" ]] && pass "Q1_X22: ./$N27_BIN, N=22: $sn snapshots before the stop, records done $sf1 -> $sl of $sof; longest copy $smc s, write $smw s" || fail "Q1_X22" "$sn snapshots, $sf1 -> $sl"
[[ "$FAIL" -gt 0 ]] && summary_exit

banner "K22: the same, kill -9 ${KILL9} s after the first snapshot (no last snapshot), then from the snapshot to the end"
SNAPK="$B/k22_snap.bin"; rm -f "$SNAPK" "$SNAPK.info" "$B/k22_rec.bin"
run22 "$LOGDIR/k22_1.log" "$B/k22_rec.bin" NQ_SNAP_OUT="$SNAPK" NQ_SNAP_SEC="$SNAP22"; stop_run "$LOGDIR/k22_1.log" "$KILL9" KILL; rck=$?
gpu_free_wait && pass "K22_gpu_empty_after_kill (return code $rck; the helper processes are gone)" || fail "K22_gpu_residue" "$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr '\n' ' ')"
ks="$(stat -c %s "$SNAPK" 2>/dev/null || echo 0)"; lk="$(lastfield "$LOGDIR/k22_1.log" '^\[gpu-snap\] n=' at_s)"
[[ "$rck" == "137" && "$ks" -eq $(( REC22 * 8 )) ]] && ! grep -q 'gpu-snap-stop' "$LOGDIR/k22_1.log" && pass "K22_killed (the snapshot file is whole: $ks B; its last write at ${lk} s of the kernel)" || fail "K22_killed" "rc=$rck snapshot $ks B for $(( REC22 * 8 ))"
run22 "$LOGDIR/k22_2.log" "$B/k22_rec.bin" NQ_SNAP_IN="$SNAPK" NQ_SNAP_OUT="$SNAPK" NQ_SNAP_SEC="$SNAP22"; wait "$RUN22_PID"; rc=$?
kk="$(field "$LOGDIR/k22_2.log" kernel_ms)"; tot="$(field "$LOGDIR/k22_2.log" total_sum)"; dk="$(lastfield "$LOGDIR/k22_2.log" 'gpu-snap-in\]' done)"
if [[ "$rc" == "0" && "$tot" == "${ORACLE[22]}" ]] && cmp -s "$B/k22_rec.bin" "$REF"; then pass "Q4_K22: after kill -9 the per-record results are the plain run's, byte for byte (started with $dk done; $kk ms more; total_sum=$tot)"
else fail "Q4_K22" "rc=$rc total_sum=${tot:-?}, per-record $(cmp -s "$B/k22_rec.bin" "$REF" && echo equal || echo DIFFERENT) ($LOGDIR/k22_2.log)"; fi

banner "R22: a snapshot of another input is refused"
env NQ_SNAP_IN="$SNAPK" CUDA_VISIBLE_DEVICES=0 NQ_MAX_BLOCKS=1120 NQ_BLOCK=64 NQ_LOGIC=qmrv NQ_HELPER_CTX=1 NQ_HELPER_MB=128 "./$CU_BIN" 21 "${INP[21]}" "$B/r.bin" > "$LOGDIR/r22.log" 2>&1; rc=$?
[[ "$rc" == "1" ]] && grep -q 'belongs to another input' "$LOGDIR/r22.log" && pass "R22_refused (return code 1: $(grep -o 'belongs to another input.*' "$LOGDIR/r22.log" | cut -c1-80))" || fail "R22" "rc=$rc ($(tail -1 "$LOGDIR/r22.log" | cut -c1-100))"
gpu_free_wait
[[ "$FAIL" -gt 0 ]] && summary_exit

banner "RUN22: $RUNNER on the N=22 input (one chunk a GPU), STOP ${RUNSTOP} s after its first snapshot, then again to the end"
kill "$CLK_PID" 2>/dev/null; wait "$CLK_PID" 2>/dev/null || true; CLK_PID=""
RD="$LOGDIR/run22"; RENV=(N=22 INPUT="${INP[22]}" ORACLE="${ORACLE[22]}" REF_SHA="${BINSHA[22]}" CU_BIN="./$N27_BIN" SNAP_SEC="$SNAP22" POLL_SEC=1 LOGDIR="$RD")
env -u CHUNKS -u GPUS -u RESUME -u SUM_ONLY "${RENV[@]}" bash "$RUNNER" > "$LOGDIR/run22_1.log" 2>&1 & RP=$!
if wait_line "$LOGDIR/run22_1.log" '^\[snap\] ' 180; then sleep "$RUNSTOP"; touch "$RD/STOP"; fi; wait "$RP"
NST="$(grep -c '^\[chunk-stopped\]' "$LOGDIR/run22_1.log")"; NCH="$(grep -c '^\[chunk-start\]' "$LOGDIR/run22_1.log")"
[[ "$NST" -ge 1 && "$NST" == "$NCH" ]] && grep -q '^OK=[0-9]*  FAIL=0' "$LOGDIR/run22_1.log" && pass "RUN22_stop ($NST of $NCH chunk(s) stopped with a last snapshot; the script's own checks OK)" || fail "RUN22_stop" "$NST of $NCH stopped ($(grep -E '^FAIL' "$LOGDIR/run22_1.log" | head -2 | tr '\n' ' '))"
env -u CHUNKS -u GPUS -u SUM_ONLY "${RENV[@]}" RESUME=1 bash "$RUNNER" > "$LOGDIR/run22_2.log" 2>&1
grep -E '^\[chunk-|^OK    (oracle|results_are)|^INFO  TIMING|^FAIL' "$LOGDIR/run22_1.log" "$LOGDIR/run22_2.log" | sed 's/^[^:]*run22_\([12]\).log:/      [\1] /' | cut -c1-230
if grep -q 'FROM THE SNAPSHOT' "$LOGDIR/run22_2.log" && grep -q '^OK    oracle_MATCH (the sum of the chunk totals)' "$LOGDIR/run22_2.log" && grep -q '^OK    oracle_MATCH (the sum over the joined results)' "$LOGDIR/run22_2.log" && grep -q '^OK    results_are_the_single_run_s' "$LOGDIR/run22_2.log" && grep -q '^OK=[0-9]*  FAIL=0' "$LOGDIR/run22_2.log" && cmp -s "$RD/bins/N22_results_per_record.bin" "$REF"; then
  pass "Q4_RUN22: stopped and resumed by $RUNNER: both totals = the oracle, results.bin ${BINSHA[22]}, per-record = the plain run's ($(grep -o 'sum_kernel_ms=[0-9.]*' "$LOGDIR/run22_2.log" | head -1) vs plain $P22)"
else fail "Q4_RUN22" "$(grep -E '^FAIL' "$LOGDIR/run22_2.log" | head -2 | tr '\n' ' ') (see $LOGDIR/run22_2.log)"; fi
apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr -d ' ' | tr '\n' ' ')"; [[ -z "${apps// /}" ]] && pass "gpu_residue_none" || fail "gpu_residue" "$apps"

banner "471: the line"
if [[ "$FAIL" -eq 0 ]]; then
  if le "$COST" "$COST_LINE_S"; then info "RULE_MET" "all HARD passed; one snapshot costs $COST s of kernel time (line ${COST_LINE_S} s; S / D = $SD) -> N = 27 runs with $RUNNER: one launch a GPU, a snapshot every 30 minutes"
  else info "RULE_NOT_MET" "all HARD passed, but one snapshot costs $COST s of kernel time (line ${COST_LINE_S} s; S / D = $SD): look at the cells before choosing the interval"; fi
fi
summary_exit
