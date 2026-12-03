/* 444_order.c (CPU exploration of 444) -- trips of the qmrv search of the default build under OTHER ROW-SLOT ORDERS.
 * The search takes, among the rows with the fewest candidates, the lowest slot: the slot order is free (set once per record).
 * For every record and every order: trips = census_node().trips (scan trips + idle pop trips), and the record's solutions (must be equal).
 * gcc -O2 -DCU='"443_kernel_maxd16.cu"' -o 444_order 444_order.c -lm ; ./444_order N in.bin out.tsv
 */
#define main cu_main
#include CU
#undef main
#define NS 64
static const char *sname[NS]; static int ns;
static int cmp_u64(const void *a, const void *b) { uint64_t x = *(const uint64_t*)a, y = *(const uint64_t*)b; return (x > y) - (x < y); }
/* rank by ascending score (ties: by the c8 rank, which is unique) */
static void rank_by(const int64_t *score, const int *c8, int n, int *rank) {
    uint64_t k[20]; for (int d = 0; d < n; d++) k[d] = ((uint64_t)(score[d] + (1 << 20)) << 16) | ((uint64_t)c8[d] << 8) | (uint64_t)d;
    qsort(k, (size_t)n, 8, cmp_u64); for (int i = 0; i < n; i++) rank[k[i] & 255] = i;
}
static int centre_rank(int d, int C, int n) { const int e = d - C; int r; if (e >= 0) r = (e <= C) ? 2 * e : d; else r = (-e <= n - 1 - C) ? (-2 * e - 1) : (n - 1 - d); return r; }
int main(int argc, char **argv) {
    int64_t N = atoll(argv[1]); FILE *f = fopen(argv[2], "rb"); if (!f) return 1; fseek(f, 0, SEEK_END); long sz = ftell(f); rewind(f); int64_t m = sz / 28;
    uint32_t *d = (uint32_t*)malloc((size_t)m * 28); if (fread(d, 28, (size_t)m, f) != (size_t)m) return 1; fclose(f);
    FILE *o = fopen(argv[3], "w"); (void)argc;
    uint32_t bm = (uint32_t)((1ULL << N) - 1), n4 = (uint32_t)(1ULL << (N - 4)); uint64_t tot[NS]; memset(tot, 0, sizeof tot); uint64_t total = 0;
    for (int64_t i = 0; i < m; i++) { const uint32_t *r = d + 7 * i; uint32_t rw[QMRV_SLOTS]; memset(rw, 0, sizeof rw); uint32_t nrows = 0, imm = 0; const uint32_t root_a = r[4] & bm; if (!root_a) continue;
        if (qmrv_rows(r[0], r[1], r[2], root_a, r[3], r[5], META_NEXT, bm, n4, rw, &nrows, &imm) != 1u) { total += (uint64_t)imm * r[6]; continue; }
        const int n = (int)nrows; uint32_t w[20]; int c8[20], pos[20], cnt[20]; const uint32_t F = bm & ~r[2]; int maxpos = 0;
        for (int dd = 0; dd < n; dd++) { w[dd] = rw[QMRV_SLOT(dd)]; c8[dd] = (int)QMRV_SLOT(dd) - 1; pos[dd] = (int)(w[dd] >> 27); cnt[dd] = __builtin_popcount(w[dd] & F); if (pos[dd] > maxpos) maxpos = pos[dd]; }
        /* attack weight of a row: free cells of the other rows on the diagonals / columns of its free cells (static) */
        int64_t att[20]; for (int a = 0; a < n; a++) { int64_t s = 0; uint32_t ca = w[a] & F; while (ca) { uint32_t b = ca & (0u - ca); ca ^= b; int bi = (int)mrv_bfind(b);
                for (int e = 0; e < n; e++) if (e != a) { uint32_t ce = w[e] & F; int dq = pos[e] - pos[a]; if (dq < 0) dq = -dq; s += (ce >> bi) & 1u; if (bi + dq < 32) s += (ce >> (bi + dq)) & 1u; if (bi - dq >= 0) s += (ce >> (bi - dq)) & 1u; } } att[a] = s; }
        int rank[NS][20]; ns = 0; int64_t sc[20];
        #define ADD(name_) sname[ns] = name_; ns++;
        for (int dd = 0; dd < n; dd++) rank[ns][dd] = c8[dd]; ADD("c8")
        static char cn[18][8]; for (int C = 0; C < 18; C++) { for (int dd = 0; dd < n; dd++) rank[ns][dd] = (C < n) ? centre_rank(dd, C, n) : c8[dd]; sprintf(cn[C], "cn%d", C); ADD(cn[C]) }
        static char pn[5][8]; for (int q = 0; q < 5; q++) { const int P4 = maxpos * (q + 2); /* centre at maxpos*(q+2)/8 */ for (int dd = 0; dd < n; dd++) { int v = 8 * pos[dd] - P4; sc[dd] = v < 0 ? -v : v; } rank_by(sc, c8, n, rank[ns]); sprintf(pn[q], "pos%d", q + 2); ADD(pn[q]) }
        for (int dd = 0; dd < n; dd++) sc[dd] = cnt[dd]; rank_by(sc, c8, n, rank[ns]); ADD("cntasc")
        for (int dd = 0; dd < n; dd++) sc[dd] = -cnt[dd]; rank_by(sc, c8, n, rank[ns]); ADD("cntdesc")
        for (int dd = 0; dd < n; dd++) sc[dd] = -att[dd]; rank_by(sc, c8, n, rank[ns]); ADD("attdesc")
        for (int dd = 0; dd < n; dd++) sc[dd] = att[dd]; rank_by(sc, c8, n, rank[ns]); ADD("attasc")
        for (int dd = 0; dd < n; dd++) sc[dd] = -(att[dd] * 16) / (cnt[dd] ? cnt[dd] : 1); rank_by(sc, c8, n, rank[ns]); ADD("attpercand")
        for (int dd = 0; dd < n; dd++) sc[dd] = dd; rank_by(sc, c8, n, rank[ns]); ADD("depth")
        for (int dd = 0; dd < n; dd++) sc[dd] = -dd; rank_by(sc, c8, n, rank[ns]); ADD("revdepth")
        { uint32_t x = (uint32_t)i * 2654435761u + 12345u; for (int dd = 0; dd < n; dd++) { x = x * 1664525u + 1013904223u; sc[dd] = (x >> 12) & 0xFFFF; } rank_by(sc, c8, n, rank[ns]); ADD("random") }
        uint64_t sol0 = 0; fprintf(o, "%lld\t%d\t%d", (long long)i, n, maxpos);
        for (int s = 0; s < ns; s++) { uint32_t rw2[QMRV_SLOTS]; memset(rw2, 0, sizeof rw2); uint32_t al = 0; for (int dd = 0; dd < n; dd++) { rw2[rank[s][dd] + 1] = w[dd]; al |= 1u << (rank[s][dd] + 1); }
            cs_rw = rw2; int cc = 0; const census_sub_t t = census_node(0, 0, F, al, -1, 0, 0, &cc);
            if (s == 0) { sol0 = t.sol; total += t.sol * r[6]; } else if (t.sol != sol0) { fprintf(stderr, "SOLUTIONS DIFFER rec %lld order %s\n", (long long)i, sname[s]); return 2; }
            tot[s] += t.trips; fprintf(o, "\t%llu", (unsigned long long)t.trips); }
        fprintf(o, "\n"); }
    fclose(o); printf("[order] N=%lld records=%lld total_sum=%llu\n", (long long)N, (long long)m, (unsigned long long)total);
    for (int s = 0; s < ns; s++) printf("%-12s trips=%llu ratio=%.4f\n", sname[s], (unsigned long long)tot[s], (double)tot[s] / (double)tot[0]);
    return 0; }
