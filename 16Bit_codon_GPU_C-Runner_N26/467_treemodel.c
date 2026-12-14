/* 467_treemodel.c -- the tree of the production search (466: fewest candidates first, ties by the slot table of QMRV_ORDER_CR, column
 * cover, two rows in closed form, QMRV_FSC 3 as the kernel has it), as a recursion that counts nodes; and variants of the rule that
 * picks what to branch on. Built on the .cu itself (qmrv_rows, qmrv_cand_pos, qmrv_slot_c). CPU only, one thread.
 *   gcc -O2 -w -DCU='"466_kernel_maxd16.cu"' -o 467_treemodel 467_treemodel.c -lm
 *   ./467_treemodel <N> <in_soa7_bin> <variant> [out_per_record]
 * Gate: variant 0 gives the kernel's own counters (gcc -DQMRV_STATS, NQ_LOGIC=qmrv): scans, dead, two, commit, place, and the same
 *   result a record. 2026-12-14, the T samples of 466 (N=21 .. 25): scans 233,464,384 / 138,940,415 / 469,796,088 / 1,554,103,715 /
 *   4,139,447,706 -- equal to the kernel's at every N.
 * variant: 0  the kernel's rule
 *          1  the column-single rule with exact counts (no row counted twice, column 0 not left out)
 *          2  0, and two single columns that need the same row: dead
 *          3  branch on a column when fewer rows offer it than the best row has candidates (exact counts; ties to the row)
 *          4  3, columns with exactly two rows only (and singles)
 *          5  no column rule at all (456's tree)
 *          6  3, and when a row and a column tie, the column
 *          7  among the rows with the fewest candidates, the one whose children die most often one step ahead (ties by slot)
 *          8  0, the HIGHEST single column (what QMRV_RB1 2 picks)
 *          9  exact counts, column 0 left out as the kernel does
 *         10  0, but the row that is evaluated again is the highest pos, not the lowest
 * A node of the kernel evaluates its lowest row again whenever it has other than 8 or 16 rows, so a column that only that row
 * offers is not seen as single (variants 0, 2, 7, 8). scan_trips = the trips of the scans alone (no pop trips).
 */
#include <stdio.h>
#define main nq_cu_main
#include CU
#undef main
static uint8_t tm_pri[32], tm_rw[QMRV_SLOTS];
static uint64_t n_scans, n_dead, n_cover, n_two, n_commit, n_place, n_fsc, n_colbr, n_trips_scan, n_dead2;
static int V;
static uint64_t tm_node(uint64_t dA, uint64_t dB, uint32_t fcol, uint32_t alive);
static int tm_child_dead(uint64_t dA, uint64_t dB, uint32_t fcol, uint32_t alive) {       /* one step ahead: a row without a candidate, or a column no row offers */
    uint32_t once = 0u, a = alive;
    while (a) { const uint32_t q = mrv_bfind(a); a ^= 1u << q; const uint32_t c = qmrv_cand_pos(q, dA, dB, fcol); if (!c) return 1; once |= c; }
    return ((fcol & ~once) & ~1u) != 0u;
}
static uint64_t tm_node(uint64_t dA, uint64_t dB, uint32_t fcol, uint32_t alive) {
    const uint32_t na = (uint32_t)__builtin_popcount(alive), sl = alive & (0u - alive);
    uint32_t cand[32], once = 0u, twice = 0u, thrice = 0u, key = 0xFFFFFFFFu, dead = 0u, a = alive;
    n_scans++;
    n_trips_scan += (na <= 8u) ? 1u : ((na <= 16u) ? 2u : 3u);
    while (a) {
        const uint32_t q = mrv_bfind(a); a ^= 1u << q;
        const uint32_t c = qmrv_cand_pos(q, dA, dB, fcol);
        cand[q] = c;
        thrice |= twice & c; twice |= once & c; once |= c;
        if (c == 0u) dead = 1u;
        const uint32_t kk = ((uint32_t)__builtin_popcount(c) << 5) + (uint32_t)tm_pri[q];
        if (kk < key) key = kk;
    }
    if (dead) { n_dead++; return 0; }
    if (((fcol & ~once) & ~1u) != 0u) { n_cover++; return 0; }
    uint32_t r_pos = tm_rw[key & 31u], av = cand[r_pos];
    if (na == 2u) {
        const uint32_t hi = mrv_bfind(alive), lo = mrv_bfind(sl), dd = hi - lo, r1 = cand[hi], r8 = cand[lo];
        n_two++;
        return (uint64_t)((uint32_t)__builtin_popcount(r1) * (uint32_t)__builtin_popcount(r8) - (uint32_t)__builtin_popcount(r1 & r8)
                          - (uint32_t)__builtin_popcount((r1 << dd) & r8) - (uint32_t)__builtin_popcount((r1 >> dd) & r8));
    }
    uint32_t colmode = 0u, cbit = 0u, crows = 0u;
    if ((av & (av - 1u)) != 0u && V != 5) {
        uint32_t tw = twice, u;
        if (V == 10 && !(na == 8u || na == 16u)) tw |= cand[mrv_bfind(alive)];                                   /* 10: the row evaluated again is the HIGHEST pos */
        if ((V == 0 || V == 2 || V == 7 || V == 8) && !(na == 8u || na == 16u)) tw |= cand[mrv_bfind(sl)];      /* the kernel evaluates the lowest row again */
        u = once & ~tw;
        if (V == 0 || V == 2 || V == 7 || V == 8 || V == 9 || V == 10) u &= ~1u;      /* 8: the kernel's rule, the HIGHEST single column (QMRV_RB1 2). 9: exact counts, column 0 left out as the kernel does */
        if (V == 2 && u != 0u) {                                   /* two single columns, one row */
            uint32_t uu = u, seen = 0u;
            while (uu) { const uint32_t b = uu & (0u - uu); uu ^= b; uint32_t rr = alive, q = 0; while (rr) { q = mrv_bfind(rr); rr ^= 1u << q; if (cand[q] & b) break; }
                if (seen & (1u << q)) { n_dead2++; return 0; } seen |= 1u << q; }
        }
        if (u != 0u) {
            const uint32_t ub = (V == 8) ? (1u << mrv_bfind(u)) : (u & (0u - u));
            uint32_t rr = alive;
            while (rr) { const uint32_t q = mrv_bfind(rr); rr ^= 1u << q; if (cand[q] & ub) { r_pos = q; break; } }
            av = ub; n_fsc++;
        } else if (V == 3 || V == 4 || V == 6) {
            /* a column offered by fewer rows than the best row has candidates */
            const uint32_t pcb = (uint32_t)__builtin_popcount(av);
            uint32_t best = (V == 6) ? pcb + 1u : pcb, bb = 0u;
            if (pcb >= 3u || V == 6) {
                uint32_t two = twice & ~thrice;                      /* exactly two rows */
                if (two != 0u && 2u < best) { best = 2u; bb = two & (0u - two); }
                if (V != 4 && bb == 0u) {
                    uint32_t cols = once;
                    while (cols) { const uint32_t b = cols & (0u - cols); cols ^= b; uint32_t cnt = 0u, rr = alive;
                        while (rr) { const uint32_t q = mrv_bfind(rr); rr ^= 1u << q; cnt += (cand[q] & b) ? 1u : 0u; }
                        if (cnt < best) { best = cnt; bb = b; } }
                }
            }
            if (bb != 0u) { colmode = 1u; cbit = bb; uint32_t rr = alive; while (rr) { const uint32_t q = mrv_bfind(rr); rr ^= 1u << q; if (cand[q] & bb) crows |= 1u << q; } n_colbr++; }
        } else if (V == 7) {
            /* among the rows that tie on the count: the row with the most children dead one step ahead */
            const uint32_t pcb = (uint32_t)__builtin_popcount(av);
            uint32_t rr = alive, bestd = 0u, bests = 99u, bq = r_pos; int first = 1;
            while (rr) { const uint32_t q = mrv_bfind(rr); rr ^= 1u << q;
                if ((uint32_t)__builtin_popcount(cand[q]) != pcb) continue;
                uint32_t c = cand[q], d = 0u;
                while (c) { const uint32_t b = c & (0u - c); c ^= b; const uint32_t bi = mrv_bfind(b);
                    d += (uint32_t)tm_child_dead(dA ^ ((uint64_t)b << q), dB ^ ((uint64_t)b << (32u - q)), fcol ^ b, alive ^ (1u << q)); (void)bi; }
                if (first || d > bestd || (d == bestd && tm_pri[q] < bests)) { bestd = d; bests = tm_pri[q]; bq = q; first = 0; }
            }
            r_pos = bq; av = cand[bq];
        }
    }
    n_commit++;
    uint64_t sol = 0;
    if (colmode) {
        while (crows) { const uint32_t q = mrv_bfind(crows); crows ^= 1u << q; n_place++;
            sol += tm_node(dA ^ ((uint64_t)cbit << q), dB ^ ((uint64_t)cbit << (32u - q)), fcol ^ cbit, alive ^ (1u << q)); }
    } else {
        while (av) { const uint32_t b = av & (0u - av); av ^= b; n_place++;
            sol += tm_node(dA ^ ((uint64_t)b << r_pos), dB ^ ((uint64_t)b << (32u - r_pos)), fcol ^ b, alive ^ (1u << r_pos)); }
    }
    return sol;
}
int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s <N> <in> <variant> [out]\n", argv[0]); return 1; }
    const int64_t N = atoll(argv[1]); V = atoi(argv[3]);
    FILE *f = fopen(argv[2], "rb"); if (!f) return 1;
    FILE *fo = (argc > 4) ? fopen(argv[4], "wb") : NULL;
    const uint32_t bm = (uint32_t)((1ULL << N) - 1), n4 = (uint32_t)(1ULL << (N - 4));
    unsigned char buf[28]; uint64_t total = 0, recs = 0; uint32_t maxrows = 0;
    while (fread(buf, 1, 28, f) == 28) {
        const uint32_t ld = read_u32_le(buf), rd = read_u32_le(buf + 4), col = read_u32_le(buf + 8), ctrl0 = read_u32_le(buf + 12), fr = read_u32_le(buf + 16), mk = read_u32_le(buf + 20), w = read_u32_le(buf + 24);
        uint32_t rwt[QMRV_SLOTS], nrows = 0u, imm = 0u; uint64_t v = 0;
        const uint32_t root_a = fr & bm;
        for (int s = 0; s < QMRV_SLOTS; s++) rwt[s] = 0u;
        recs++;
        if (root_a != 0u) {
            const uint32_t rc = qmrv_rows(ld, rd, col, root_a, ctrl0, mk, META_NEXT, bm, n4, rwt, &nrows, &imm);
            if (rc == 2u) { fprintf(stderr, "rows overflow\n"); return 1; }
            if (rc == 1u) {
                uint64_t fA = 0, fB = 0; uint32_t alive = 0u; const uint32_t fcol = bm & ~col;
                const int cr = (nrows > (uint32_t)(QMRV_ORDER_C + QMRV_ORDER_CD)) ? (int)nrows - QMRV_ORDER_CD : QMRV_ORDER_C;
                if (nrows > maxrows) maxrows = nrows;
                for (uint32_t dd = 0u; dd < nrows; dd++) {
                    const uint32_t w_ = rwt[QMRV_SLOT((int)dd)], q = w_ >> 27, c = w_ & fcol, s = qmrv_slot_c((int)dd, cr);
                    fA |= (uint64_t)c << q; fB |= (uint64_t)c << (32u - q); alive |= 1u << q; tm_pri[q] = (uint8_t)s; tm_rw[s] = (uint8_t)q;
                }
                v = tm_node(~fA, ~fB, fcol, alive);
            } else v = (uint64_t)imm;
        }
        v *= (uint64_t)w; total += v;
        if (fo) { unsigned char o[8]; for (int b = 0; b < 8; b++) o[b] = (unsigned char)(v >> (8 * b)); fwrite(o, 1, 8, fo); }
    }
    printf("[treemodel] N=%lld variant=%d records=%llu rows=%u total_sum=%llu scans=%llu dead=%llu cover=%llu two=%llu commit=%llu place=%llu singles=%llu colbranch=%llu dead2=%llu scan_trips=%llu\n",
           (long long)N, V, (unsigned long long)recs, maxrows, (unsigned long long)total, (unsigned long long)n_scans, (unsigned long long)n_dead, (unsigned long long)n_cover,
           (unsigned long long)n_two, (unsigned long long)n_commit, (unsigned long long)n_place, (unsigned long long)n_fsc, (unsigned long long)n_colbr, (unsigned long long)n_dead2, (unsigned long long)n_trips_scan);
    return 0;
}
