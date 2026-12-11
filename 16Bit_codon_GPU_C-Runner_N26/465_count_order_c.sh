#!/usr/bin/env bash
# 465_count_order_c.sh -- CPU only (no GPU, no nvcc, nothing of production changes): how many trips 463's search makes when the centre of
#   the tie order (QMRV_ORDER_C: the schedule depth that gets slot 1; 8 since 436) is 8, 9, 10 or 11, on the samples of N=21 .. 25 that
#   465_validate.sh's T step used (the same records: with C=8 the trips must be 291298852 / 174272147 / 598061237 / 2001407585 /
#   5409955861). Why: C=8 was chosen at N=21 (15 rows) on 12/3; on my side, records with 16, 17 and 18 rows make 0.5 %, 1.4 % and 1.6 %
#   fewer trips with C=9 or 10 (small samples, records of another shape) -- this counts it on the real inputs.
#   A record's result must not depend on C (checked against C=8).
# Run:  bash 465_count_order_c.sh 2>&1 | tee 465_count_order_c_stdout.log     (about 10 minutes; CS="8 9 10" or JOBS=4 to change)
# Out:  465_count_order_c_<time>/ (logs, table.txt)  ->  465_count_order_c_<time>.tar.gz
set -u
CU_SRC="${CU_SRC:-465_kernel_maxd16.cu}"; CS="${CS:-8 9 10 11}"; JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"; CPU_TIMEOUT="${CPU_TIMEOUT:-90m}"
declare -A IN=([21]="constellations_N21_6.bin.soa_ref_361.bin.maxd14only_363.bin.sched394f.bin" [22]="constellations_N22_7.bin.soa_ref_361.bin.maxd14only_363.bin.sched394f.bin" [23]="constellations_N23_7.bin.soa_ref_361.bin.maxd16only_413.bin.sched394f.bin" [24]="constellations_N24_7.bin.soa_ref_361.bin.d16only_415.bin.sched394f.bin" [25]="constellations_N25_7.bin.soa_ref_361.bin.d17only_417.bin.sched394f.bin")
declare -A EVERY=([21]=4000 [22]=60000 [23]=150000 [24]=400000 [25]=1500000)
declare -A T465=([21]=291298852 [22]=174272147 [23]=598061237 [24]=2001407585 [25]=5409955861)      # 465_validate.sh's T step, the default (C=8)
TS="$(date +%Y%m%d_%H%M%S)"; OUT="465_count_order_c_${TS}"; B="$OUT/bins"; TAB="$OUT/table.txt"
locate() { for d in . ../15Bit_codon_GPU_C-Runner; do [[ -s "$d/$1" ]] && { echo "$d/$1"; return; }; done; }
[[ -s "$CU_SRC" ]] || { echo "no $CU_SRC in this directory"; exit 1; }
case " $CS " in *" 8 "*) ;; *) echo "CS must contain 8 (the reference)"; exit 1 ;; esac
mkdir -p "$B"
for c in $CS; do
  gcc -O2 -x c -DQMRV_STATS -DQMRV_ORDER_C="$c" -o "$B/cpu_c$c" "$CU_SRC" -lm > "$OUT/gcc_c$c.log" 2>&1 || { echo "gcc failed for C=$c: $(grep -m1 error "$OUT/gcc_c$c.log")"; exit 1; }
done
NS=""
for n in 25 24 23 22 21; do
  f="$(locate "${IN[$n]}")"; [[ -n "$f" ]] || { echo "N=$n: ${IN[$n]} not found: left out"; continue; }
  off=$(( ${EVERY[$n]} / 2 )); [[ "$n" == "21" ]] && off=0
  python3 - "$f" "$B/slice_N$n.bin" "${EVERY[$n]}" "$off" <<'PYEOF'
import sys, os
src, dst, k, off = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
n = os.path.getsize(src) // 28
with open(src, 'rb') as f, open(dst, 'wb') as g:
    for i in range(off, n, k):
        f.seek(28 * i); g.write(f.read(28))
PYEOF
  NS="$NS $n"
done
[[ -n "$NS" ]] || { echo "no input found"; exit 1; }
echo "counting: N =$NS, C = $CS, $JOBS at a time (start $(date +%T))"
export B OUT CPU_TIMEOUT
for n in $NS; do for c in $CS; do echo "$n $c"; done; done | xargs -P "$JOBS" -n 2 bash -c '
  NQ_LOGIC=qmrv timeout "$CPU_TIMEOUT" "$B/cpu_c$2" "$1" "$B/slice_N$1.bin" "$B/r_N$1_c$2.bin" > "$OUT/cpu_N$1_c$2.log" 2>&1
  echo "  done N=$1 C=$2 rc=$? $(date +%T)"' _
trips_of() { grep -o 'trips=[0-9]*' "$1" 2>/dev/null | head -1 | cut -d= -f2; }
BAD=0
{
  echo "465_count_order_c $(date -Is)   source $CU_SRC   the trips of the search by QMRV_ORDER_C (8 = 463), on the T step's samples"
  printf '%-4s %-8s %-5s' "N" "records" "rows"; for c in $CS; do printf ' %16s' "C=$c"; done; printf '   best\n'
  for n in 21 22 23 24 25; do
    case " $NS " in *" $n "*) ;; *) continue ;; esac
    recs=$(( $(wc -c < "$B/slice_N$n.bin") / 28 ))
    rows="$(NQ_LOGIC=rowscan "$B/cpu_c8" "$n" "$B/slice_N$n.bin" /dev/null 2>&1 | grep -o 'max_rows=[0-9]*' | head -1 | cut -d= -f2)"
    t8="$(trips_of "$OUT/cpu_N${n}_c8.log")"
    printf '%-4s %-8s %-5s' "$n" "$recs" "${rows:-?}"; best=""; bt=""
    for c in $CS; do
      t="$(trips_of "$OUT/cpu_N${n}_c$c.log")"
      if [[ -z "$t" || -z "$t8" ]]; then printf ' %16s' "no reading"; continue; fi
      if ! cmp -s "$B/r_N${n}_c$c.bin" "$B/r_N${n}_c8.bin"; then printf ' %16s' "RESULT DIFFERS"; BAD=$((BAD+1)); continue; fi
      printf ' %16s' "$(awk -v a="$t" -v b="$t8" 'BEGIN{printf "%.4f", a/b}')"
      if [[ -z "$bt" || "$t" -lt "$bt" ]]; then bt="$t"; best="$c"; fi
    done
    printf '   C=%s\n' "${best:-?}"
    [[ -n "$t8" && "$t8" != "${T465[$n]}" ]] && echo "     note: N=$n C=8 made $t8 trips; 465_validate.sh's T step had ${T465[$n]} (another sample or another source?)"
    printf '%-19s' "     trips"; for c in $CS; do printf ' %16s' "$(trips_of "$OUT/cpu_N${n}_c$c.log")"; done; echo
  done
  echo "a record's result differs from C=8 in $BAD cell(s)"
} | tee "$TAB"
rm -rf "$B"
tar czf "${OUT}.tar.gz" "$OUT" 2>/dev/null && echo "tarball: ${OUT}.tar.gz"
exit "$BAD"
