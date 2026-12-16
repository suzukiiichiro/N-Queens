#!/usr/bin/env bash
# 422_build_input26.sh -- builds the N = 26 input of ./422_kernel_n26. No GPU. (417_build_input25.sh, for N = 26.)
#
#   N26a  stream      ./422Py -g 26 26 32 960 1 0 7 11   -> constellations_N26_7.bin (+ .done); 7 preset queens (16 B a record)
#   N26b  maxd check  ./422Py -g 26 26 32 960 1 0 7 34   -> [maxd-check-done] required_maxd=18                          HARD
#   N26c  361 dump    ./422Py -g 26 26 32 960 1 0 7 32   -> <stream>.soa_ref_361.bin (40 B a record)
#   N26d  filter      MAXDEPTH=18 python3 413_filter_maxd16_only.py <dump> <dump>.d18only_422.bin   (28 B a record, every record kept)
#   N26e  sched       python3 422_sched_sort.py sched <filtered> <filtered>.sched394f.bin             (394f's order; a few hundred MB of RAM)
#   N26f  rowscan     NQ_LOGIC=rowscan ./422_kernel_n26_cpu 26 <sched> /dev/null  -> every record: 19 rows, pos <= 31, verdict=OK   HARD
#   N26g  sample      python3 422_gen_sample.py: the records of some start constellations (every 400th, and the 10 that get more
#                     preset queens), made by plain Python from the .py's own functions, must all be in the input (the Codon
#                     build and plain Python agree on them), and NO record of the input may have a function id 8 .. 11      HARD
#                     (those are the records that count too many boards: preset_queens_for_sc() in the .py keeps them out)
#
# Every stage is skipped when its output is there with the right size: the script can be run again after a stop.
# Sizes for 142,647,042 records: stream 2.3 GB, dump 5.7 GB, filtered 4.0 GB, sched 4.0 GB. Needs 16 GB free; the dump is
# removed after the filter (CLEAN_DUMP=0 keeps it). The time of the stream stage is not known; each stage prints its wall time.
#
# USAGE   nohup bash 422_build_input26.sh > 422_build_input26_stdout.log 2>&1 &      (or inside screen)
set -u
REV="422_input26"
PY_SRC="${PY_SRC:-422Py_kernel_maxd16_final.py}"; PY_BIN="${PY_BIN:-${PY_SRC%.py}}"; CODON="${CODON:-codon}"
CU_SRC="${CU_SRC:-422_kernel_maxd16.cu}"; CPU_BIN="${CPU_BIN:-422_kernel_n26_cpu}"
FILTER="${FILTER:-413_filter_maxd16_only.py}"; SORTER="${SORTER:-422_sched_sort.py}"; GENS="${GENS:-422_gen_sample.py}"
STREAM="${STREAM:-constellations_N26_7.bin}"
EXPECT_MAXD="${EXPECT_MAXD:-18}"; CLEAN_DUMP="${CLEAN_DUMP:-1}"
EXPECT_RECORDS="${EXPECT_RECORDS-142647042}"     # counted off the machine with the .py's own functions under plain Python (EXPECT_RECORDS= turns the check off)
G_STRIDE="${G_STRIDE:-400}"; G_OFFSET="${G_OFFSET:-200}"        # N26g: every 400th start constellation (81 of 32,496)
G_EXTRA="${G_EXTRA-13585 13586 13587 13588 13589 15400 15401 15402 17194 17195}"   # and the 10 with j <= 14 (8 or 9 preset queens)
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
grep -q '^REV_TAG:str="422"' "$PY_SRC" && pass "py_is_422" || { fail "py_is_422" "wrong REV_TAG"; summary_exit; }
DUMP="${STREAM}.soa_ref_361.bin"; FILT="${DUMP}.d18only_422.bin"; SCHED="${FILT}.sched394f.bin"
FREE_GB="$(df -BG . | awk 'NR==2{gsub("G","",$4); print $4}')"
if [[ -s "$SCHED" ]]; then info "disk" "${FREE_GB} GB free; $SCHED is there"
elif [[ "${FREE_GB:-0}" -ge 16 ]]; then pass "disk_free_${FREE_GB}G"
else fail "disk" "only ${FREE_GB} GB free (the N=26 files need about 14 GB while they are built)"; summary_exit; fi
{ echo "=== $REV env (pre) $(date -Is) ==="; uname -a; free -g; df -h .; nproc; } > "$LOGDIR/00_env_pre.txt" 2>&1
if [[ ! -x "$PY_BIN" || "$PY_SRC" -nt "$PY_BIN" ]]; then "$CODON" build -release "$PY_SRC" > "$LOGDIR/06_codon.log" 2>&1; fi
[[ -x "$PY_BIN" ]] && pass "py_binary[$PY_BIN]" || { fail "codon_build" "$(tail -3 "$LOGDIR/06_codon.log")"; summary_exit; }
gcc -O2 -x c -DQMRV_N26=1 -o "$CPU_BIN" "$CU_SRC" -lm > "$LOGDIR/07_gcc.log" 2>&1
[[ -x "$CPU_BIN" ]] && pass "cpu_binary[$CPU_BIN] (-DQMRV_N26=1)" || { fail "gcc_build" "$(grep -m2 error "$LOGDIR/07_gcc.log")"; summary_exit; }

# ---- N26a: stream
done_count() { [[ -f "$1.done" ]] && tr -dc '0-9' < "$1.done" || echo 0; }
if [[ -s "$STREAM" && "$(done_count "$STREAM")" -gt 0 && $(( $(size_of "$STREAM") / 16 )) -eq "$(done_count "$STREAM")" ]]; then info "N26a_stream" "reuse $STREAM (done=$(done_count "$STREAM"))"
else
  stage N26a "${WRAP[@]}" "./$PY_BIN" -g 26 26 32 960 1 0 7 11 > "$LOGDIR/1_N26a_stream.stdout" 2>&1
  grep -E 'stream-build-summary|stream-cache' "$LOGDIR/1_N26a_stream.stdout" | tail -2
  grep -qE 'preset_queens=7' "$LOGDIR/1_N26a_stream.stdout" && pass "N26a_preset_queens_7" || { fail "N26a_preset_queens_7" "$(grep -o 'preset_queens=[0-9]*' "$LOGDIR/1_N26a_stream.stdout" | head -1) $(tail -2 "$LOGDIR/1_N26a_stream.stdout" | tr '\n' ' ' | cut -c1-200)"; summary_exit; }
fi
[[ -s "$STREAM" && "$(done_count "$STREAM")" -gt 0 && $(( $(size_of "$STREAM") / 16 )) -eq "$(done_count "$STREAM")" ]] && pass "N26a_stream_present ($(size_of "$STREAM") B, done=$(done_count "$STREAM"))" || { fail "N26a_stream" "$STREAM missing or not complete (size $(size_of "$STREAM"), done $(done_count "$STREAM"))"; summary_exit; }

# ---- N26b: required_maxd (the stream is scanned in chunks, 414)
stage N26b "${WRAP[@]}" "./$PY_BIN" -g 26 26 32 960 1 0 7 34 > "$LOGDIR/2_N26b_maxd.stdout" 2>&1
MAXD="$(grep -o 'required_maxd=[0-9]*' "$LOGDIR/2_N26b_maxd.stdout" | head -1 | cut -d= -f2)"; REC="$(grep -o '\[maxd-check-done\].*records=[0-9]*' "$LOGDIR/2_N26b_maxd.stdout" | grep -o 'records=[0-9]*' | cut -d= -f2)"
grep '\[maxd-check-done\]' "$LOGDIR/2_N26b_maxd.stdout"
[[ "$MAXD" == "$EXPECT_MAXD" && -n "$REC" ]] && pass "N26b_required_maxd_${EXPECT_MAXD} (records=$REC)" || { fail "N26b_required_maxd" "required_maxd=${MAXD:-?} != $EXPECT_MAXD (19 row slots hold depth 18), or no record count; stop"; summary_exit; }
[[ "$REC" == "$(done_count "$STREAM")" ]] && pass "N26b_records_are_the_stream_s" || { fail "N26b_records" "$REC != the stream's $(done_count "$STREAM")"; summary_exit; }
if [[ -n "$EXPECT_RECORDS" ]]; then [[ "$REC" == "$EXPECT_RECORDS" ]] && pass "N26b_records_as_counted_off_the_machine ($REC)" || { fail "N26b_records_vs_count" "$REC != $EXPECT_RECORDS (counted with plain Python)"; summary_exit; }; fi

# ---- N26c / N26d: 361 dump, filter (depth <= 18; the filter stops above MAXDEPTH)
if [[ -s "$FILT" && "$(size_of "$FILT")" -eq $(( REC * 28 )) ]]; then info "N26d_filter" "reuse $FILT"
elif [[ -s "$SCHED" && "$(size_of "$SCHED")" -eq $(( REC * 28 )) ]]; then info "N26d_filter" "not needed: $SCHED is there"
else
  if [[ -s "$DUMP" && "$(size_of "$DUMP")" -eq $(( REC * 40 )) ]]; then info "N26c_dump" "reuse $DUMP"
  else stage N26c "${WRAP[@]}" "./$PY_BIN" -g 26 26 32 960 1 0 7 32 > "$LOGDIR/3_N26c_dump.stdout" 2>&1; grep '\[soa-ref-dump-done\]' "$LOGDIR/3_N26c_dump.stdout"; fi
  [[ "$(size_of "$DUMP")" -eq $(( REC * 40 )) ]] && pass "N26c_dump_records_${REC}" || { fail "N26c_dump" "$DUMP size $(size_of "$DUMP") != ${REC} x 40"; summary_exit; }
  stage N26d env MAXDEPTH=18 python3 "$FILTER" "$DUMP" "$FILT" > "$LOGDIR/5_N26d_filter.log" 2>&1
  grep -E '^\[filter-(done|depth)' "$LOGDIR/5_N26d_filter.log" | head -3
  [[ "$(size_of "$FILT")" -eq $(( REC * 28 )) ]] && pass "N26d_filtered_records_${REC} (every record kept)" || { fail "N26d_filter" "$FILT size $(size_of "$FILT") != ${REC} x 28: $(tail -1 "$LOGDIR/5_N26d_filter.log" | cut -c1-160)"; summary_exit; }
  [[ "$CLEAN_DUMP" == "1" ]] && { rm -f "$DUMP"; info "N26c_dump" "removed (CLEAN_DUMP=1; the filtered file has every record)"; }
fi

# ---- N26e: the schedule order
if [[ -s "$SCHED" && "$(size_of "$SCHED")" -eq $(( REC * 28 )) ]]; then info "N26e_sched" "reuse $SCHED"
else stage N26e python3 "$SORTER" sched "$FILT" "$SCHED" > "$LOGDIR/6_N26e_sched.log" 2>&1; grep -E '\[permute-done\]|ERROR' "$LOGDIR/6_N26e_sched.log" | cut -c1-260; fi
[[ "$(size_of "$SCHED")" -eq $(( REC * 28 )) ]] && pass "N26e_sched_records_${REC} ($SCHED)" || { fail "N26e_sched" "$SCHED size $(size_of "$SCHED") != ${REC} x 28"; summary_exit; }

# ---- N26f: the gate of every new input -- each record walked as the kernel's set-up walks it
stage N26f env NQ_LOGIC=rowscan "./$CPU_BIN" 26 "$SCHED" /dev/null > "$LOGDIR/7_N26f_rowscan.log" 2>&1
RS="$(grep '^\[rowscan-done\]' "$LOGDIR/7_N26f_rowscan.log" | tail -1)"; echo "$RS" | cut -c1-240
grep -q "records=$REC searched=.* max_rows=19 .*rows_overflow=0 cover_exceeds_rows=0 rows_lt_2=0 table_ne_masks=0 verdict=OK" <<< "$RS" && pass "N26f_rowscan_every_record ($(grep -o 'min_rows=[0-9]* max_rows=[0-9]* max_pos=[0-9]*' <<< "$RS"))" || { fail "N26f_rowscan" "$(grep -E 'ERROR|rowscan-done|rowscan\]' "$LOGDIR/7_N26f_rowscan.log" | tail -1 | cut -c1-220)"; summary_exit; }

# ---- N26g: records made by plain Python from the .py's functions are in the input; no record of the functions 8 .. 11
stage N26g python3 "$GENS" "$PY_SRC" 26 7 "$G_STRIDE" "$G_OFFSET" 0 "$LOGDIR/n26_py_records.bin" > "$LOGDIR/8_N26g_gen.log" 2>&1
for x in $G_EXTRA; do python3 "$GENS" "$PY_SRC" 26 7 32496 "$x" 0 "$LOGDIR/n26_py_one.bin" >> "$LOGDIR/8_N26g_gen.log" 2>&1; cat "$LOGDIR/n26_py_one.bin" >> "$LOGDIR/n26_py_records.bin"; done
grep -c 'gen-sample-done' "$LOGDIR/8_N26g_gen.log" | sed 's/^/[gen-sample] runs: /' 
python3 - "$LOGDIR/n26_py_records.bin" "$SCHED" > "$LOGDIR/8_N26g_member.log" 2>&1 <<'PYEOF'
import sys, collections
s = open(sys.argv[1], 'rb').read()
want = collections.Counter(s[i:i + 28] for i in range(0, len(s), 28))
got = collections.Counter(); p5 = 0; total = 0
with open(sys.argv[2], 'rb') as f:
    while True:
        b = f.read(28 << 18)
        if not b: break
        for i in range(0, len(b), 28):
            r = b[i:i + 28]
            if r in want: got[r] += 1
            if 8 <= (r[12] & 31) <= 11: p5 += 1
        total += len(b) // 28
missing = sum(1 for r in want if got[r] < 1); more = sum(1 for r in want if got[r] > 1)   # a start constellation may be in the list twice: presence, not the number of times
print("[member-done] python_records=%d distinct=%d missing=%d found_more_often=%d verdict=%s" % (len(s) // 28, len(want), missing, more, "OK" if missing == 0 and len(s) > 0 else "FAIL"))
print("[p5-done] records=%d function_8_to_11=%d verdict=%s" % (total, p5, "OK" if p5 == 0 else "FAIL"))
PYEOF
cat "$LOGDIR/8_N26g_member.log"
grep -q 'missing=0 .*verdict=OK' "$LOGDIR/8_N26g_member.log" && pass "N26g_python_made_records_are_in_the_input ($(grep -o 'python_records=[0-9]*' "$LOGDIR/8_N26g_member.log"))" || fail "N26g_member" "$(tail -1 "$LOGDIR/8_N26g_member.log" | cut -c1-200)"
grep -q "^\[p5-done\] records=$REC function_8_to_11=0 verdict=OK" "$LOGDIR/8_N26g_member.log" && pass "N26g_no_record_of_the_functions_8_to_11 (all $REC records)" || fail "N26g_p5" "$(grep '^\[p5-done\]' "$LOGDIR/8_N26g_member.log" | cut -c1-160)"
rm -f "$LOGDIR/n26_py_records.bin" "$LOGDIR/n26_py_one.bin" "$LOGDIR"/n26_py_*.plain

{ echo "=== $REV env (post) $(date -Is) ==="; free -g; df -h .; ls -la "$STREAM"*; sha256sum "$SCHED"; } > "$LOGDIR/99_env_post.txt" 2>&1
info "N26_input_ready" "records=$REC required_maxd=$MAXD sched=$SCHED sha=$(grep "$SCHED" "$LOGDIR/99_env_post.txt" | tail -1 | cut -c1-16) disk_free_now=$(df -BG . | awk 'NR==2{print $4}')"
info "next" "bash 422_run26.sh   (RECORDS=$REC for a machine without the input: SUM_ONLY)"
summary_exit
