#!/usr/bin/env python3
# 470_gen_sample.py -- sample records (N = 26, 27), made with the .py's own generator code under plain Python.
#
# The functions below are taken as text from the driver .py (not rewritten): to_ijkl .. symmetry90, check_rotations, preset_queens_for_sc,
# get_jasmin, jasmin, set_pre_queens_cached, set_pre_queens, build_soa_for_range. The list of start constellations and the
# five start masks are the loop of gen_constellations_stream_to_bin. Output: 28-byte SoA7 records (ld rd col ctrl0 free
# markctrl w_lo), the kernel's input, for the start constellations chosen (every STRIDE-th of the sorted list, or all).
#
#   python3 470_gen_sample.py <driver.py> <N> <preset_queens> <stride> <offset> <max_records_per_sc> <out_soa7.bin> [fids]
#   stride 0 = all start constellations (small N only: the check against the known totals).
#   max_records_per_sc: 0 = every record of a picked start constellation; K > 0 = K of them, evenly spaced;
#                       -1 = cover: one record for each function id (ctrl0 & 31), the middle one of its records in the picked set.
#   fids (cover only): a comma list -- only these function ids are kept (the rare ones need many start constellations).
# Beside <out_soa7.bin> it writes <out_soa7.bin>.plain: one line a record for 470_plain_count.c (N ld rd col row k l LD RD w --
# the record as the preset recursion left it, before build_soa_for_range and before the 32-bit words).
import re, struct, sys, __future__

def take(src, names):
    out = []
    for nm in names:
        m = re.search(r'^def ' + nm + r'\(.*?(?=^(?:def |class |[A-Za-z_#@]))', src, re.S | re.M)
        if not m: raise SystemExit('function not found: ' + nm)
        out.append(m.group(0))
    return '\n'.join(out)

def main():
    drv, N, pq, stride, offset, cap, outp = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), sys.argv[7]
    only = set(int(x) for x in sys.argv[8].split(',')) if len(sys.argv) > 8 else None
    src = open(drv, encoding='utf-8').read()
    names = ['to_ijkl', 'mirvert', 'ffmin', 'geti', 'getj', 'getk', 'getl', 'rot90', 'symmetry', 'symmetry90', 'check_rotations',
             'get_jasmin', 'jasmin', 'set_pre_queens_cached', 'set_pre_queens', 'build_soa_for_range', 'preset_queens_for_sc']
    code = take(src, names).replace('    @par\n', '')
    g = {'u32': lambda x: int(x) & 0xFFFFFFFF, 'u64': int, 'jasmin_cache_global': {}, 'use_visited_prune': False,
         'DISABLE_CONSTELLATION_SIGNATURE_PRUNE': True}
    m = re.search(r'^DISABLE_CONSTELLATION_SIGNATURE_PRUNE\s*(?::\s*bool\s*)?=\s*(True|False)', src, re.M)
    if m: g['DISABLE_CONSTELLATION_SIGNATURE_PRUNE'] = (m.group(1) == 'True')
    exec(compile(code, 'driver-functions', 'exec', flags=__future__.annotations.compiler_flag), g)
    to_ijkl, check_rotations, get_jasmin = g['to_ijkl'], g['check_rotations'], g['get_jasmin']
    geti, getj, getk, getl = g['geti'], g['getj'], g['getk'], g['getl']

    class Soa:  # TaskSoA of the .py
        def __init__(s, n):
            for a in ('ld', 'rd', 'col', 'row', 'ctrl0', 'free', 'markctrl', 'jmark', 'end', 'mark1', 'mark2', 'funcid', 'ijkl'):
                setattr(s, a + '_arr', [0] * n)

    halfN, N1, N2 = (N + 1) // 2, N - 1, N - 2
    ijkl_list = set()
    if N % 2 == 1:
        center = N // 2
        ijkl_list.update(to_ijkl(i, j, center, l) for l in range(center + 1, N1) for i in range(center + 1, N1) if i != (N1) - l
                         for j in range(N - center - 2, 0, -1) if j != i and j != l if not check_rotations(ijkl_list, i, j, center, l, N))
    ijkl_list.update(to_ijkl(i, j, k, l) for k in range(1, halfN) for l in range(k + 1, N1) for i in range(k + 1, N1) if i != (N1) - l
                     for j in range(N - k - 2, 0, -1) if j != i and j != l if not check_rotations(ijkl_list, i, j, k, l, N))
    ijkl_list.update({to_ijkl(0, j, 0, l) for j in range(1, N2) for l in range(j + 1, N1)})
    ijkl_list = {get_jasmin(N, c) for c in ijkl_list}
    scs = sorted(ijkl_list)
    picked = scs if stride <= 0 else scs[offset::stride]
    L = 1 << N1
    nrec = 0
    by_fid = {}
    with open(outp, 'wb') as fo, open(outp + '.plain', 'w') as fp:
        for sc in picked:
            i, j, k, l = geti(sc), getj(sc), getk(sc), getl(sc)
            Lj, Li, Ll = L >> j, L >> i, L >> l
            ld = ((L >> (i - 1)) if i > 0 else 0) | (1 << (N - k))
            rd = (L >> (i + 1)) | (1 << (l - 1))
            col = 1 | L | Li | Lj
            LD, RD = Lj | Ll, Lj | (1 << k)
            counter, cons = [0], []
            g['set_pre_queens_cached'](N, ijkl_list, set(), ld, rd, col, k, l, 1, 3 if j == N1 else 4, LD, RD, counter, cons, g['preset_queens_for_sc'](N, j, pq), set(), set(), {})
            base = to_ijkl(i, j, k, l)
            for c in cons: c['plain'] = '%d %d %d %d %d %d %d %d %d' % (N, c['ld'], c['rd'], c['col'], c['startijkl'] >> 20, k, l, LD, RD)
            for c in cons:
                c['startijkl'] |= base
                for key in ('ld', 'rd', 'col'): c[key] &= 0xFFFFFFFF      # the stream file keeps 32 bits of each
            if cap > 0 and len(cons) > cap:
                step = len(cons) / cap
                cons = [cons[int(t * step)] for t in range(cap)]
            n = len(cons)
            if n == 0: continue
            soa, w = Soa(n), [0] * n
            g['build_soa_for_range'](N, cons, 0, n, soa, w)
            for t in range(n):
                rec = struct.pack('<7I', soa.ld_arr[t], soa.rd_arr[t], soa.col_arr[t], soa.ctrl0_arr[t], soa.free_arr[t], soa.markctrl_arr[t], w[t])
                pl = '%s %d\n' % (cons[t]['plain'], w[t])
                if cap < 0:
                    if only is None or soa.funcid_arr[t] in only: by_fid.setdefault(soa.funcid_arr[t], []).append((rec, pl))
                else: fo.write(rec); fp.write(pl); nrec += 1
        for fid in sorted(by_fid):
            rec, pl = by_fid[fid][len(by_fid[fid]) // 2]
            fo.write(rec); fp.write(pl); nrec += 1
    print('[gen-sample-done] N=%d preset_queens=%d start_constellations=%d picked=%d records=%d out=%s' % (N, pq, len(scs), len(picked), nrec, outp))

main()
