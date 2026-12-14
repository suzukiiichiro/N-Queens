#!/usr/bin/env bash
# 466_slices_for_count.sh -- CPU only, a few seconds, nothing is built and the GPU is not used.
#   Cuts the small samples of the N=21 .. 25 inputs that the T step of 465 / 466 counts on (A: the same records, so the trips counted
#   on them are the ones on record -- 291,298,852 / 174,272,147 / 594,902,907 / 1,978,927,992 / 5,282,497,640 with 466's default build),
#   and a second sample of the same size from other records (B: to check a finding of A on records it was not found on).
#   A record is 28 bytes; the five A files hold 507 / 479 / 295 / 167 / 65 records. Everything goes into one tarball (about 100 kB).
# Run:  bash 466_slices_for_count.sh          (in the directory of 466_validate.sh; the inputs are looked for here and in ../15Bit_codon_GPU_C-Runner)
set -u
REV=466; TS="$(date +%Y%m%d_%H%M%S)"; OUT="${OUT:-${REV}_slices_${TS}}"
declare -A IN=([21]="constellations_N21_6.bin.soa_ref_361.bin.maxd14only_363.bin.sched394f.bin" [22]="constellations_N22_7.bin.soa_ref_361.bin.maxd14only_363.bin.sched394f.bin" [23]="constellations_N23_7.bin.soa_ref_361.bin.maxd16only_413.bin.sched394f.bin" [24]="constellations_N24_7.bin.soa_ref_361.bin.d16only_415.bin.sched394f.bin" [25]="constellations_N25_7.bin.soa_ref_361.bin.d17only_417.bin.sched394f.bin")
declare -A EVERY=([21]=4000 [22]=60000 [23]=150000 [24]=400000 [25]=1500000)          # 466_validate.sh, the T step
declare -A WANT=([21]=507 [22]=479 [23]=295 [24]=167 [25]=65)                           # records of A in 466's run
locate() { for d in . ../15Bit_codon_GPU_C-Runner; do [[ -s "$d/$1" ]] && { echo "$d/$1"; return; }; done; }
mkdir -p "$OUT" || { echo "cannot make $OUT"; exit 1; }
MAN="$OUT/${REV}_slices_manifest.txt"; echo "$REV slices  $(date -Is)" > "$MAN"
BAD=0; MISSING=0
for n in 21 22 23 24 25; do
  f="$(locate "${IN[$n]}")"
  if [[ -z "$f" ]]; then echo "N=$n: ${IN[$n]} not found -- left out"; echo "N=$n input not found" >> "$MAN"; MISSING=$((MISSING+1)); continue; fi
  k="${EVERY[$n]}"; offa=$(( k / 2 )); offb=0; [[ "$n" == "21" ]] && { offa=0; offb=$(( k / 2 )); }
  python3 - "$f" "$OUT/slice_N${n}_A.bin" "$OUT/slice_N${n}_B.bin" "$k" "$offa" "$offb" <<'PYEOF' || { echo "N=$n: the slicing failed"; BAD=$((BAD+1)); continue; }
import sys, os
src, da, db, k, oa, ob = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
size = os.path.getsize(src)
if size % 28 != 0: sys.exit("input size %d is not a multiple of 28" % size)
n = size // 28
with open(src, 'rb') as f:
    for dst, off in ((da, oa), (db, ob)):
        with open(dst, 'wb') as g:
            for i in range(off, n, k):
                f.seek(28 * i); g.write(f.read(28))
PYEOF
  ra=$(( $(wc -c < "$OUT/slice_N${n}_A.bin") / 28 )); rb=$(( $(wc -c < "$OUT/slice_N${n}_B.bin") / 28 )); recs=$(( $(stat -Lc %s "$f") / 28 ))
  note="A is the T step's sample"; [[ "$ra" == "${WANT[$n]}" ]] || { note="A has $ra records, 466's T step had ${WANT[$n]}: a different input file?"; BAD=$((BAD+1)); }
  line="N=$n  input $f ($recs records)  every ${k}-th: A from $offa = $ra records ($(sha256sum "$OUT/slice_N${n}_A.bin" | cut -c1-16)), B from $offb = $rb records ($(sha256sum "$OUT/slice_N${n}_B.bin" | cut -c1-16))  -- $note"
  echo "$line"; echo "$line" >> "$MAN"
done
tar czf "${OUT}.tar.gz" "$OUT" && echo "tarball: ${OUT}.tar.gz  ($(stat -c %s "${OUT}.tar.gz") bytes)"
echo "inputs not found: $MISSING   samples that are not the T step's: $BAD"
[[ "$MISSING" == "0" && "$BAD" == "0" ]]
