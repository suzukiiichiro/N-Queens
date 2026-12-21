#!/usr/bin/env python3
# 470_sc_list.py -- the start constellations of N, made with the driver .py's own functions under plain Python (as 469_gen_sample.py).
#   python3 470_sc_list.py <driver.py> <N> <preset_queens> [norule]   ->  i j k l preset   (sorted by the constellation's number)
import re, sys, __future__
def take(src, names):
    out = []
    for nm in names:
        m = re.search(r'^def ' + nm + r'\(.*?(?=^(?:def |class |[A-Za-z_#@]))', src, re.S | re.M)
        if not m: raise SystemExit('function not found: ' + nm)
        out.append(m.group(0))
    return '\n'.join(out)
def load(drv):
    src = open(drv, encoding='utf-8').read()
    names = ['to_ijkl', 'mirvert', 'ffmin', 'geti', 'getj', 'getk', 'getl', 'rot90', 'symmetry', 'symmetry90', 'check_rotations',
             'get_jasmin', 'jasmin', 'set_pre_queens_cached', 'set_pre_queens', 'build_soa_for_range', 'preset_queens_for_sc']
    code = take(src, names).replace('    @par\n', '')
    g = {'u32': lambda x: int(x) & 0xFFFFFFFF, 'u64': int, 'jasmin_cache_global': {}, 'use_visited_prune': False, 'DISABLE_CONSTELLATION_SIGNATURE_PRUNE': True}
    m = re.search(r'^DISABLE_CONSTELLATION_SIGNATURE_PRUNE\s*(?::\s*bool\s*)?=\s*(True|False)', src, re.M)
    if m: g['DISABLE_CONSTELLATION_SIGNATURE_PRUNE'] = (m.group(1) == 'True')
    exec(compile(code, 'driver-functions', 'exec', flags=__future__.annotations.compiler_flag), g)
    return g
def sc_list(g, N):
    to_ijkl, check_rotations, get_jasmin = g['to_ijkl'], g['check_rotations'], g['get_jasmin']
    halfN, N1, N2 = (N + 1) // 2, N - 1, N - 2
    s = set()
    if N % 2 == 1:
        center = N // 2
        s.update(to_ijkl(i, j, center, l) for l in range(center + 1, N1) for i in range(center + 1, N1) if i != (N1) - l
                 for j in range(N - center - 2, 0, -1) if j != i and j != l if not check_rotations(s, i, j, center, l, N))
    s.update(to_ijkl(i, j, k, l) for k in range(1, halfN) for l in range(k + 1, N1) for i in range(k + 1, N1) if i != (N1) - l
             for j in range(N - k - 2, 0, -1) if j != i and j != l if not check_rotations(s, i, j, k, l, N))
    s.update({to_ijkl(0, j, 0, l) for j in range(1, N2) for l in range(j + 1, N1)})
    return sorted({get_jasmin(N, c) for c in s})
if __name__ == '__main__':
    g = load(sys.argv[1]); N = int(sys.argv[2]); pq = int(sys.argv[3]); norule = len(sys.argv) > 4 and sys.argv[4] == 'norule'
    for sc in sc_list(g, N):
        i, j, k, l = g['geti'](sc), g['getj'](sc), g['getk'](sc), g['getl'](sc)
        print(i, j, k, l, pq if norule else g['preset_queens_for_sc'](N, j, pq))
