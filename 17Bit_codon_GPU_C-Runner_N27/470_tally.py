#!/usr/bin/env python3
# 470_tally.py -- from 470_count_records' lines (records by start row of each start constellation) to what the pipeline sees:
# function id, marks and schedule depth of each (start constellation, start row), by the driver's own build_soa_for_range()
# (ld / rd / col do not enter them) and the filter's schedule_depth_for_task().
#   python3 470_tally.py <driver.py> <filter.py> <N> < counts
import sys, importlib.util, collections
sys.path.insert(0, sys.path[0])
import importlib
sl = importlib.import_module('470_sc_list')
g = sl.load(sys.argv[1]); N = int(sys.argv[3])
spec = importlib.util.spec_from_file_location('filt', sys.argv[2]); filt = importlib.util.module_from_spec(spec); spec.loader.exec_module(filt)
class Soa:
    def __init__(s, n):
        for a in ('ld', 'rd', 'col', 'row', 'ctrl0', 'free', 'markctrl', 'jmark', 'end', 'mark1', 'mark2', 'funcid', 'ijkl'): setattr(s, a + '_arr', [0] * n)
tot = 0; by_depth = collections.Counter(); by_fid = collections.Counter(); by_start = collections.Counter(); by_pq = collections.Counter(); sc_pq = collections.Counter()
p5 = 0; p5_sc = set(); past = 0; gap = 99; maxpos = 0; by_w = collections.Counter(); nsc = 0; empty = 0; biggest = (0, None)
for line in sys.stdin:
    p = line.split(); i, j, k, l, pq = map(int, p[:5]); nsc += 1; sc_pq[pq] += 1
    if len(p) == 5: empty += 1
    scn = 0
    for x in p[5:]:
        row, c = x.split(':'); row = int(row); c = int(c); scn += c
        cons = [{'ld': 0, 'rd': 0, 'col': 0, 'startijkl': (row << 20) | g['to_ijkl'](i, j, k, l), 'solutions': 0}]
        soa, w = Soa(1), [0]
        g['build_soa_for_range'](N, cons, 0, 1, soa, w)
        d = filt.schedule_depth_for_task(soa.ctrl0_arr[0], soa.markctrl_arr[0])
        fid = soa.funcid_arr[0]
        tot += c; by_depth[d] += c; by_fid[fid] += c; by_start[row] += c; by_pq[pq] += c; by_w[w[0]] += c
        if 8 <= fid <= 11: p5 += c; p5_sc.add((i, j, k, l))
        maxpos = max(maxpos, soa.end_arr[0] - row)
        if soa.jmark_arr[0]:
            gap = min(gap, soa.jmark_arr[0] - row)
            if row > soa.jmark_arr[0]: past += c      # function 2 would wait for a row that is behind it: such a record counts nothing (470)
    if scn > biggest[0]: biggest = (scn, (i, j, k, l, pq))
f = lambda c: ' '.join('%s:%d' % kv for kv in sorted(c.items()))
print('[tally] N=%d start_constellations=%d (without a record: %d) records=%d' % (N, nsc, empty, tot))
print('[tally] start constellations by preset: ' + f(sc_pq)); print('[tally] records by preset: ' + f(by_pq))
print('[tally] records by depth: ' + f(by_depth) + '   -> rows = depth + 1, max %d' % (max(by_depth) + 1))
print('[tally] records by start row: ' + f(by_start)); print('[tally] records by function id (%d ids): ' % len(by_fid) + f(by_fid))
print('[tally] function 8..11: %d records of %d start constellations   endmark - start (max): %d   records by w: %s' % (p5, len(p5_sc), maxpos, f(by_w)))
print('[tally] start row past the j mark: %d records (smallest jmark - start: %d)' % (past, gap))
print('[tally] the largest start constellation: %d records %s;  sizes: stream %.1f GB, dump %.1f GB, input %.1f GB, per-record results %.1f GB' % (biggest[0], biggest[1], tot * 16 / 1e9, tot * 40 / 1e9, tot * 28 / 1e9, tot * 8 / 1e9))
