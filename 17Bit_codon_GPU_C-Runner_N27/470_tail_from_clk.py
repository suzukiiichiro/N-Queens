#!/usr/bin/env python3
# 470_tail_from_clk.py -- the tail of each chunk of a 469_run26.sh run, from the power samples (clk_gpu*.tsv, one every 5 s).
#   python3 470_tail_from_clk.py <469_g5_26_logs>          (the directory with N23 .. N26 inside)
# "tail" = from the last sample at or above THR x the chunk's full power (the median of its middle half) to the chunk's end.
# "idle-equivalent" = sum over the tail of (1 - (P - 70 W) / (full - 70 W)) x 5 s: what the falling power says was not working.
import sys, csv, datetime as dt, statistics as st, bisect
root = sys.argv[1]
def ptime(s): return dt.datetime.strptime(s.strip(), "%Y/%m/%d %H:%M:%S.%f")
for N in (23, 24, 25, 26):
    d = f"{root}/N{N}"
    clk = {}
    for g in range(4):
        T, P = [], []
        for i, line in enumerate(open(f"{d}/clk_gpu{g}.tsv", errors="replace")):
            p = line.split(",")
            if i == 0 or len(p) < 6: continue
            try: T.append(ptime(p[0])); P.append(float(p[3]))
            except ValueError: pass
        clk[g] = (T, P)
    rows = [r for r in csv.DictReader(open(f"{d}/2_chunk_events.tsv"), delimiter="\t")]
    out = []
    for r in rows:
        g = int(r["gpu"]); s = dt.datetime.fromisoformat(r["start"]).replace(tzinfo=None); e = dt.datetime.fromisoformat(r["end"]).replace(tzinfo=None)
        kms = float(r["kernel_ms"]); T, P = clk[g]
        a, b = bisect.bisect_left(T, s), bisect.bisect_right(T, e)
        t, p = T[a:b], P[a:b]
        if len(p) < 8: continue
        n = len(p); full = st.median(p[n // 4: 3 * n // 4])
        res = {}
        for thr in (0.95, 0.90, 0.75, 0.50):
            k = n - 1
            while k > 0 and p[k] < thr * full: k -= 1
            res[thr] = (e - t[k]).total_seconds()
        # equivalent idle time in the last stretch below 95 %: sum (1 - (P - idle)/(full - idle)) dt, idle = 70 W
        idle = 70.0; k = n - 1; eq = 0.0
        while k > 0 and p[k] < 0.95 * full:
            eq += max(0.0, 1 - (p[k] - idle) / (full - idle)) * (t[k] - t[k - 1]).total_seconds(); k -= 1
        out.append((int(r["chunk"]), kms / 1000, (e - s).total_seconds() - kms / 1000, full, res, eq))
    K = sum(o[1] for o in out)
    def col(f): v = [f(o) for o in out]; return sum(v), st.median(v), max(v)
    print(f"N={N} chunks={len(out)} kernel {K/3600:.2f} h  interval {(clk[0][0][1]-clk[0][0][0]).total_seconds():.0f} s")
    s_, m_, x_ = col(lambda o: o[2]); print(f"  wall - kernel per chunk (cut, load, start):  sum {s_:8.0f} s  median {m_:6.1f}  max {x_:6.1f}   = {100*s_/K:.3f} % of kernel")
    for thr in (0.95, 0.90, 0.75, 0.50):
        s_, m_, x_ = col(lambda o: o[4][thr]); print(f"  tail: power < {thr:.2f} x full to the end:     sum {s_:8.0f} s  median {m_:6.1f}  max {x_:6.1f}   = {100*s_/K:.3f} % of kernel")
    s_, m_, x_ = col(lambda o: o[5]); print(f"  tail as idle-equivalent time (70 W idle):    sum {s_:8.0f} s  median {m_:6.1f}  max {x_:6.1f}   = {100*s_/K:.3f} % of kernel")
    print(f"  full power median over chunks {st.median(o[3] for o in out):.0f} W")
