#!/usr/bin/env python3
# 470_sched_sort.py -- (469_sched_sort.py under 470's name; nothing else changed) the schedule order of 394f_permute_soa7.py ("sched"), for files too large for it.
#
#   python3 470_sched_sort.py sched <in_soa7.bin> <out_soa7.bin>
#
# The order: a stable sort by (markctrl << 32) | ctrl0 -- records of one key keep the order of the input. The output is the
# same file, byte for byte, as 394f's sched (469_validate.sh compares the two on the N = 21 .. 23 inputs).
# 394f holds the whole file as Python objects (an index list, and a list of 7 n ints for the output): about 21 GB for the
# 1.3e8 records of N = 26. This one counts the records of each key (pass 1), gives each key its place in the output, and copies
# the records there block by block (pass 2) through a mapped output file; pass 3 reads the output back (field sums, key order).
# Its own memory is a few hundred MB whatever the size; the page cache does the rest.
# The [permute-done] line has the fields of 394f's.
import sys, os, array, mmap

REC = 28
BLOCK = 1 << 18          # records a read

def blocks(path, n):
    with open(path, 'rb') as f:
        done = 0
        while done < n:
            buf = f.read(min(BLOCK, n - done) * REC)
            if len(buf) == 0 or len(buf) % REC != 0:
                sys.exit(f"ERROR: short read of {path} at record {done}")
            a = array.array('I'); a.frombytes(buf)
            if sys.byteorder != 'little': a.byteswap()
            yield done, buf, a
            done += len(buf) // REC

def main():
    if len(sys.argv) != 4 or sys.argv[1] != 'sched':
        sys.exit("Usage: 470_sched_sort.py sched <in.bin> <out.bin>")
    src, dst = sys.argv[2], sys.argv[3]
    size = os.path.getsize(src)
    if size == 0 or size % REC != 0:
        sys.exit(f"ERROR: {src} size {size} not a multiple of {REC}")
    n = size // REC
    # pass 1: records of each key, first and last input index of each key, field sums
    cnt, first, last, sums = {}, {}, {}, [0] * 7
    for base, buf, a in blocks(src, n):
        for f in range(7): sums[f] += sum(a[f::7])
        i = base
        for c, m in zip(a[3::7], a[5::7]):
            k = (m << 32) | c
            if k in cnt: cnt[k] += 1
            else: cnt[k] = 1; first[k] = i
            last[k] = i
            i += 1
    keys = sorted(cnt)
    pos, acc = {}, 0
    for k in keys:
        pos[k] = acc; acc += cnt[k]
    # pass 2: copy each run of equal keys to its key's place
    tmp = dst + ".tmp"
    kept = 0
    with open(tmp, 'wb+') as fo:
        fo.truncate(size)
        mm = mmap.mmap(fo.fileno(), size)
        prev = -1
        for base, buf, a in blocks(src, n):
            cs, ms = a[3::7], a[5::7]
            nrec, i = len(cs), 0
            while i < nrec:
                c, m = cs[i], ms[i]
                j = i + 1
                while j < nrec and cs[j] == c and ms[j] == m: j += 1
                k = (m << 32) | c
                p = pos[k]
                mm[p * REC:(p + j - i) * REC] = buf[i * REC:j * REC]
                pos[k] = p + (j - i)
                kept += (j - i - 1) + (1 if k == prev else 0)
                prev = k
                i = j
        mm.flush(); mm.close()
    # a pair that crosses from one key to the next and was adjacent in the input (394f counts these too)
    for x in range(1, len(keys)):
        if first[keys[x]] == last[keys[x - 1]] + 1: kept += 1
    # pass 3: read back -- the same field sums, keys never decreasing
    osums, prevk = [0] * 7, -1
    for base, buf, a in blocks(tmp, n):
        for f in range(7): osums[f] += sum(a[f::7])
        cs, ms = a[3::7], a[5::7]
        k0 = (ms[0] << 32) | cs[0]
        if k0 < prevk: sys.exit(f"ERROR: key order broken at record {base}")
        pk = k0
        for c, m in zip(cs, ms):
            k = (m << 32) | c
            if k < pk: sys.exit(f"ERROR: key order broken in the block at record {base}")
            pk = k
        prevk = pk
    if osums != sums:
        sys.exit(f"ERROR: checksum mismatch after permutation: in={sums} out={osums}")
    os.replace(tmp, dst)
    print(f"[permute-done] mode=sched seed=- records={n} "
          f"raw_adjacent_pairs_kept={kept} ({100.0*kept/max(1,n-1):.1f}%) checksum_records={n} "
          f"checksum_fieldsums={'/'.join(str(x) for x in sums)} out={dst}")
    print(f"[sched-sort-info] distinct_keys={len(keys)} passes=3 block_records={BLOCK}")

if __name__ == '__main__':
    main()
