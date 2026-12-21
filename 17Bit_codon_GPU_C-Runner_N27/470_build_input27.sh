#!/usr/bin/env bash
# 470_build_input27.sh -- builds the N = 27 input of ./470_kernel_n27. No GPU. (469_build_input26.sh, for N = 27.)
#
#   N27a  stream      ./470Py -g 27 27 32 960 1 0 7 11   -> constellations_N27_7.bin (+ .done); 7 preset queens (16 B a record)
#   N27b  maxd check  ./470Py -g 27 27 32 960 1 0 7 34   -> [maxd-check-done] required_maxd=19                          HARD
#   N27c  361 dump    ./470Py -g 27 27 32 960 1 0 7 32   -> <stream>.soa_ref_361.bin (40 B a record)
#   N27d  filter      MAXDEPTH=19 python3 413_filter_maxd16_only.py <dump> <dump>.d19only_470.bin   (28 B a record, every record kept;
#                     the depth histogram is the one counted off the machine: 16:14420515 17:16426314 18:6707560 19:199996156)   HARD
#   N27e  sched       python3 470_sched_sort.py sched <filtered> <filtered>.sched394f.bin             (394f's order; a few hundred MB of RAM)
#   N27f  rowscan     NQ_LOGIC=rowscan ./470_kernel_n27_cpu 27 <sched> /dev/null  -> every record: 20 rows, pos <= 31, verdict=OK   HARD
#   N27g  sample      python3 470_gen_sample.py: the records of some start constellations (every 400th, and 12 of the 126 that get more
#                     preset queens -- 20,000 records of each), made by plain Python from the .py's own functions, must all be in the
#                     input, and NO record of the input may have a function id 8 .. 11 or a start row past its j mark             HARD
#                     (8 .. 11: the records that count too many boards, preset_queens_for_sc() in the .py keeps them out.
#                      past the j mark: the records that count nothing, 470's notes; none exists at N = 27 with these preset counts.)
#
# Every stage is skipped when its output is there with the right size: the script can be run again after a stop.
# Sizes for 237,550,545 records: stream 3.8 GB, dump 9.5 GB, filtered 6.7 GB, sched 6.7 GB. Needs 24 GB free; the dump is
# removed after the filter (CLEAN_DUMP=0 keeps it). The filter holds the whole dump in memory (about 10 GB). The largest start
# constellation has 7,411,529 records (N = 26: 500,656): the stream stage holds one start constellation at a time.
# N = 26 took 18 minutes on NQ_CRunner2 (48 vCPU); the time here is not known; each stage prints its wall time.
#
# USAGE   nohup bash 470_build_input27.sh > 470_build_input27_stdout.log 2>&1 &      (or inside screen)
set -u
REV="470_input27"
PY_SRC="${PY_SRC:-470Py_kernel_maxd16_final.py}"; PY_BIN="${PY_BIN:-${PY_SRC%.py}}"; CODON="${CODON:-codon}"
CU_SRC="${CU_SRC:-470_kernel_maxd16.cu}"; CPU_BIN="${CPU_BIN:-470_kernel_n27_cpu}"
FILTER="${FILTER:-413_filter_maxd16_only.py}"; SORTER="${SORTER:-470_sched_sort.py}"; GENS="${GENS:-470_gen_sample.py}"
STREAM="${STREAM:-constellations_N27_7.bin}"
EXPECT_MAXD="${EXPECT_MAXD:-19}"; CLEAN_DUMP="${CLEAN_DUMP:-1}"
EXPECT_RECORDS="${EXPECT_RECORDS-237550545}"     # counted off the machine with the .py's own functions (470_sc_list.py / 470_count_records.c; EXPECT_RECORDS= turns the check off)
EXPECT_HIST="${EXPECT_HIST-16:14420515 17:16426314 18:6707560 19:199996156}"   # the depths, counted the same way (EXPECT_HIST= turns the check off)
G_STRIDE="${G_STRIDE:-400}"; G_OFFSET="${G_OFFSET:-200}"        # N27g: every 400th start constellation (97 of 38,604)
NSC="${NSC:-38604}"
G_EXTRA="${G_EXTRA-17303 17304 15225 15231 17309 21398 13140 13157 15249 17324 19378 21415}"   # and 12 of the 126 with j <= 16 (10, 9 and 8 preset queens)
G_EXTRA_CAP="${G_EXTRA_CAP:-20000}"                             # so many records of each of them, evenly spaced (the two with 10 preset queens have 7 million)
RAM_GB="$(awk '/MemTotal/{printf "%d", $2/1048576}' /proc/meminfo)"
MEM_MAX="${MEM_MAX:-$([[ "$RAM_GB" -ge 60 ]] && echo 100G || echo 26G)}"
TS="$(date +%Y%m%d_%H%M%S)"; LOGDIR="${LOGDIR:-${REV}_${TS}}"; mkdir -p "$LOGDIR"
PASS=0; FAIL=0; declare -a FAILED_CHECKS=()
pass() { PASS=$((PASS+1)); echo "OK    $1"; }
fail() { FAIL=$((FAIL+1)); FAILED_CHECKS+=("$1"); echo "FAIL  $1: $2"; }
info() { echo "INFO  $1: $2"; }
summary_exit() { echo; echo "===== ${REV} summary ====="; echo "OK=$PASS  FAIL=$FAIL"; for c in "${FAILED_CHECKS[@]}"; do echo "  - $c"; done; tar czf "${LOGDIR}.tar.gz" "$LOGDIR" 2>/dev/null && echo "tarball: ${LOGDIR}.tar.gz"; [[ "$FAIL" -gt 0 ]] && exit 1; exit 0; }
stage() { local name="$1"; shift; local t0; t0=$(date +%s); info "${name}_start" "$(date -Is)  $*"; "$@"; local rc=$?; info "${name}_end" "rc=$rc $(( $(date +%s)-t0 )) s"; return $rc; }
size_of() { stat -Lc %s "$1" 2>/dev/null || echo 0; }
if WRAPPED="$(systemd-run --scope -p MemoryMax="$MEM_MAX" --quiet true 2>&1)"; then WRAP=(systemd-run --scope -p "MemoryMax=$MEM_MAX" --quiet); pass "cgroup_wrapper_available (MemoryMax=$MEM_MAX, RAM $RAM_GB GB)"
elif WRAPPED="$(systemd-run --user --scope -p MemoryMax="$MEM_MAX" --quiet true 2>&1)"; then WRAP=(systemd-run --user --scope -p "MemoryMax=$MEM_MAX" --quiet); pass "cgroup_wrapper_available (--user, MemoryMax=$MEM_MAX, RAM $RAM_GB GB)"
else WRAP=(); info "cgroup_wrapper" "systemd-run unavailable ($WRAPPED) -- running WITHOUT a memory ceiling (RAM $RAM_GB GB)"; fi

grep -q '^def preset_queens_for_sc(' "${PY_SRC:-x}" 2>/dev/null || { fail "py_has_preset_queens_for_sc" "$PY_SRC lacks the rule that keeps the functions 8 .. 11 out"; summary_exit; }
for f in "$PY_SRC" "$CU_SRC" "$FILTER" "$SORTER" "$GENS" rev386_validation_helpers.py; do [[ -f "$f" ]] && pass "file_present[$f]" || fail "file_present[$f]" "missing"; done
[[ "$FAIL" -gt 0 ]] && summary_exit
grep -q '^REV_TAG:str="470"' "$PY_SRC" && pass "py_is_470" || { fail "py_is_470" "wrong REV_TAG"; summary_exit; }
DUMP="${STREAM}.soa_ref_361.bin"; FILT="${DUMP}.d19only_470.bin"; SCHED="${FILT}.sched394f.bin"
FREE_GB="$(df -BG . | awk 'NR==2{gsub("G","",$4); print $4}')"
if [[ -s "$SCHED" ]]; then info "disk" "${FREE_GB} GB free; $SCHED is there"
elif [[ "${FREE_GB:-0}" -ge 24 ]]; then pass "disk_free_${FREE_GB}G"
else fail "disk" "only ${FREE_GB} GB free (the N=27 files need about 20 GB while they are built; 24 GB asked)"; summary_exit; fi
{ echo "=== $REV env (pre) $(date -Is) ==="; uname -a; free -g; df -h .; nproc; } > "$LOGDIR/00_env_pre.txt" 2>&1
if [[ ! -x "$PY_BIN" || "$PY_SRC" -nt "$PY_BIN" ]]; then "$CODON" build -release "$PY_SRC" > "$LOGDIR/06_codon.log" 2>&1; fi
[[ -x "$PY_BIN" ]] && pass "py_binary[$PY_BIN]" || { fail "codon_build" "$(tail -3 "$LOGDIR/06_codon.log")"; summary_exit; }
gcc -O2 -x c -DQMRV_N27=1 -o "$CPU_BIN" "$CU_SRC" -lm > "$LOGDIR/07_gcc.log" 2>&1
[[ -x "$CPU_BIN" ]] && pass "cpu_binary[$CPU_BIN] (-DQMRV_N27=1)" || { fail "gcc_build" "$(grep -m2 error "$LOGDIR/07_gcc.log")"; summary_exit; }

# ---- N27a: stream
done_count() { [[ -f "$1.done" ]] && tr -dc '0-9' < "$1.done" || echo 0; }
if [[ -s "$STREAM" && "$(done_count "$STREAM")" -gt 0 && $(( $(size_of "$STREAM") / 16 )) -eq "$(done_count "$STREAM")" ]]; then info "N27a_stream" "reuse $STREAM (done=$(done_count "$STREAM"))"
else
  stage N27a "${WRAP[@]}" "./$PY_BIN" -g 27 27 32 960 1 0 7 11 > "$LOGDIR/1_N27a_stream.stdout" 2>&1
  grep -E 'stream-build-summary|stream-cache' "$LOGDIR/1_N27a_stream.stdout" | tail -2
  grep -qE 'preset_queens=7' "$LOGDIR/1_N27a_stream.stdout" && pass "N27a_preset_queens_7" || { fail "N27a_preset_queens_7" "$(grep -o 'preset_queens=[0-9]*' "$LOGDIR/1_N27a_stream.stdout" | head -1) $(tail -2 "$LOGDIR/1_N27a_stream.stdout" | tr '\n' ' ' | cut -c1-200)"; summary_exit; }
fi
[[ -s "$STREAM" && "$(done_count "$STREAM")" -gt 0 && $(( $(size_of "$STREAM") / 16 )) -eq "$(done_count "$STREAM")" ]] && pass "N27a_stream_present ($(size_of "$STREAM") B, done=$(done_count "$STREAM"))" || { fail "N27a_stream" "$STREAM missing or not complete (size $(size_of "$STREAM"), done $(done_count "$STREAM"))"; summary_exit; }

# ---- N27b: required_maxd (the stream is scanned in chunks, 414)
stage N27b "${WRAP[@]}" "./$PY_BIN" -g 27 27 32 960 1 0 7 34 > "$LOGDIR/2_N27b_maxd.stdout" 2>&1
MAXD="$(grep -o 'required_maxd=[0-9]*' "$LOGDIR/2_N27b_maxd.stdout" | head -1 | cut -d= -f2)"; REC="$(grep -o '\[maxd-check-done\].*records=[0-9]*' "$LOGDIR/2_N27b_maxd.stdout" | grep -o 'records=[0-9]*' | cut -d= -f2)"
grep '\[maxd-check-done\]' "$LOGDIR/2_N27b_maxd.stdout"
[[ "$MAXD" == "$EXPECT_MAXD" && -n "$REC" ]] && pass "N27b_required_maxd_${EXPECT_MAXD} (records=$REC)" || { fail "N27b_required_maxd" "required_maxd=${MAXD:-?} != $EXPECT_MAXD (20 row slots hold depth 19), or no record count; stop"; summary_exit; }
[[ "$REC" == "$(done_count "$STREAM")" ]] && pass "N27b_records_are_the_stream_s" || { fail "N27b_records" "$REC != the stream's $(done_count "$STREAM")"; summary_exit; }
if [[ -n "$EXPECT_RECORDS" ]]; then [[ "$REC" == "$EXPECT_RECORDS" ]] && pass "N27b_records_as_counted_off_the_machine ($REC)" || { fail "N27b_records_vs_count" "$REC != $EXPECT_RECORDS (counted with plain Python)"; summary_exit; }; fi

# ---- N27c / N27d: 361 dump, filter (depth <= 19; the filter stops above MAXDEPTH)
if [[ -s "$FILT" && "$(size_of "$FILT")" -eq $(( REC * 28 )) ]]; then info "N27d_filter" "reuse $FILT"
elif [[ -s "$SCHED" && "$(size_of "$SCHED")" -eq $(( REC * 28 )) ]]; then info "N27d_filter" "not needed: $SCHED is there"
else
  if [[ -s "$DUMP" && "$(size_of "$DUMP")" -eq $(( REC * 40 )) ]]; then info "N27c_dump" "reuse $DUMP"
  else stage N27c "${WRAP[@]}" "./$PY_BIN" -g 27 27 32 960 1 0 7 32 > "$LOGDIR/3_N27c_dump.stdout" 2>&1; grep '\[soa-ref-dump-done\]' "$LOGDIR/3_N27c_dump.stdout"; fi
  [[ "$(size_of "$DUMP")" -eq $(( REC * 40 )) ]] && pass "N27c_dump_records_${REC}" || { fail "N27c_dump" "$DUMP size $(size_of "$DUMP") != ${REC} x 40"; summary_exit; }
  stage N27d env MAXDEPTH=19 python3 "$FILTER" "$DUMP" "$FILT" > "$LOGDIR/5_N27d_filter.log" 2>&1
  grep -E '^\[filter-(done|depth)' "$LOGDIR/5_N27d_filter.log" | head -3
  HIST="$(grep '^\[filter-depth-histogram\]' "$LOGDIR/5_N27d_filter.log" | sed 's/^\[filter-depth-histogram\] //')"
  if [[ -n "$EXPECT_HIST" ]]; then [[ "$HIST" == "$EXPECT_HIST" ]] && pass "N27d_depths_as_counted_off_the_machine ($HIST)" || { fail "N27d_depths" "$HIST != $EXPECT_HIST"; summary_exit; }; fi
  [[ "$(size_of "$FILT")" -eq $(( REC * 28 )) ]] && pass "N27d_filtered_records_${REC} (every record kept)" || { fail "N27d_filter" "$FILT size $(size_of "$FILT") != ${REC} x 28: $(tail -1 "$LOGDIR/5_N27d_filter.log" | cut -c1-160)"; summary_exit; }
  [[ "$CLEAN_DUMP" == "1" ]] && { rm -f "$DUMP"; info "N27c_dump" "removed (CLEAN_DUMP=1; the filtered file has every record)"; }
fi

# ---- N27e: the schedule order
if [[ -s "$SCHED" && "$(size_of "$SCHED")" -eq $(( REC * 28 )) ]]; then info "N27e_sched" "reuse $SCHED"
else stage N27e python3 "$SORTER" sched "$FILT" "$SCHED" > "$LOGDIR/6_N27e_sched.log" 2>&1; grep -E '\[permute-done\]|ERROR' "$LOGDIR/6_N27e_sched.log" | cut -c1-260; fi
[[ "$(size_of "$SCHED")" -eq $(( REC * 28 )) ]] && pass "N27e_sched_records_${REC} ($SCHED)" || { fail "N27e_sched" "$SCHED size $(size_of "$SCHED") != ${REC} x 28"; summary_exit; }

# ---- N27f: the gate of every new input -- each record walked as the kernel's set-up walks it
stage N27f env NQ_LOGIC=rowscan "./$CPU_BIN" 27 "$SCHED" /dev/null > "$LOGDIR/7_N27f_rowscan.log" 2>&1
RS="$(grep '^\[rowscan-done\]' "$LOGDIR/7_N27f_rowscan.log" | tail -1)"; echo "$RS" | cut -c1-240
grep -q "records=$REC searched=.* max_rows=20 .*rows_overflow=0 cover_exceeds_rows=0 rows_lt_2=0 table_ne_masks=0 verdict=OK" <<< "$RS" && pass "N27f_rowscan_every_record ($(grep -o 'min_rows=[0-9]* max_rows=[0-9]* max_pos=[0-9]*' <<< "$RS"))" || { fail "N27f_rowscan" "$(grep -E 'ERROR|rowscan-done|rowscan\]' "$LOGDIR/7_N27f_rowscan.log" | tail -1 | cut -c1-220)"; summary_exit; }

# ---- N27g: records made by plain Python from the .py's functions are in the input; no record of the functions 8 .. 11, none past its j mark
stage N27g python3 "$GENS" "$PY_SRC" 27 7 "$G_STRIDE" "$G_OFFSET" 0 "$LOGDIR/n27_py_records.bin" > "$LOGDIR/8_N27g_gen.log" 2>&1
for x in $G_EXTRA; do python3 "$GENS" "$PY_SRC" 27 7 "$NSC" "$x" "$G_EXTRA_CAP" "$LOGDIR/n27_py_one.bin" >> "$LOGDIR/8_N27g_gen.log" 2>&1; cat "$LOGDIR/n27_py_one.bin" >> "$LOGDIR/n27_py_records.bin"; done
grep -c 'gen-sample-done' "$LOGDIR/8_N27g_gen.log" | sed 's/^/[gen-sample] runs: /' 
python3 - "$LOGDIR/n27_py_records.bin" "$SCHED" > "$LOGDIR/8_N27g_member.log" 2>&1 <<'PYEOF'
import sys, collections
s = open(sys.argv[1], 'rb').read()
want = collections.Counter(s[i:i + 28] for i in range(0, len(s), 28))
got = collections.Counter(); p5 = 0; past = 0; total = 0
with open(sys.argv[2], 'rb') as f:
    while True:
        b = f.read(28 << 18)
        if not b: break
        for i in range(0, len(b), 28):
            r = b[i:i + 28]
            if r in want: got[r] += 1
            c = r[12]
            if (c & 31) < 12:                                   # the functions 0 .. 11: j < N - 3, the record has a j mark
                if (c & 31) >= 8: p5 += 1
                if (((c | (r[13] << 8)) >> 5) & 31) > (r[20] & 31): past += 1
        total += len(b) // 28
missing = sum(1 for r in want if got[r] < 1); more = sum(1 for r in want if got[r] > 1)   # a start constellation may be in the list twice: presence, not the number of times
print("[member-done] python_records=%d distinct=%d missing=%d found_more_often=%d verdict=%s" % (len(s) // 28, len(want), missing, more, "OK" if missing == 0 and len(s) > 0 else "FAIL"))
print("[p5-done] records=%d function_8_to_11=%d verdict=%s" % (total, p5, "OK" if p5 == 0 else "FAIL"))
print("[jmark-done] records=%d start_past_the_j_mark=%d verdict=%s" % (total, past, "OK" if past == 0 else "FAIL"))
PYEOF
cat "$LOGDIR/8_N27g_member.log"
grep -q 'missing=0 .*verdict=OK' "$LOGDIR/8_N27g_member.log" && pass "N27g_python_made_records_are_in_the_input ($(grep -o 'python_records=[0-9]*' "$LOGDIR/8_N27g_member.log"))" || fail "N27g_member" "$(tail -1 "$LOGDIR/8_N27g_member.log" | cut -c1-200)"
grep -q "^\[p5-done\] records=$REC function_8_to_11=0 verdict=OK" "$LOGDIR/8_N27g_member.log" && pass "N27g_no_record_of_the_functions_8_to_11 (all $REC records)" || fail "N27g_p5" "$(grep '^\[p5-done\]' "$LOGDIR/8_N27g_member.log" | cut -c1-160)"
grep -q "^\[jmark-done\] records=$REC start_past_the_j_mark=0 verdict=OK" "$LOGDIR/8_N27g_member.log" && pass "N27g_no_record_starts_past_its_j_mark (all $REC records)" || fail "N27g_jmark" "$(grep '^\[jmark-done\]' "$LOGDIR/8_N27g_member.log" | cut -c1-160)"
rm -f "$LOGDIR/n27_py_records.bin" "$LOGDIR/n27_py_one.bin" "$LOGDIR"/n27_py_*.plain

{ echo "=== $REV env (post) $(date -Is) ==="; free -g; df -h .; ls -la "$STREAM"*; sha256sum "$SCHED"; } > "$LOGDIR/99_env_post.txt" 2>&1
info "N27_input_ready" "records=$REC required_maxd=$MAXD sched=$SCHED sha=$(grep "$SCHED" "$LOGDIR/99_env_post.txt" | tail -1 | cut -c1-16) disk_free_now=$(df -BG . | awk 'NR==2{print $4}')"
info "next" "bash 470_run27.sh   (RECORDS=$REC for a machine without the input: SUM_ONLY). Not before 471 has settled the chunks."
summary_exit
