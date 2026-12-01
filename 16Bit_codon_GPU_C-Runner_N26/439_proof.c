/* 439_proof.c (CPU exploration of 439) -- how small could the refutation of a solution-free subtree be?
 * Model = the qmrv search of 436 (rows of the record from the .cu's qmrv_rows, the same dead tests: a row without a
 * candidate, a free column no row offers; two rows left = leaf). For every k-th MAXIMAL solution-free subtree:
 *   mrv   scans the search spends in it (fewest candidates, lowest slot among equals)
 *   tie   the best over all choices among the rows with the fewest candidates
 *   opt   the best over ALL row choices (branch and bound; capped work -> upper bound of the optimum)
 * gcc -O2 -DCU='"439_kernel_maxd16.cu"' -o 439_proof 439_proof.c -lm ;  ./439_proof N in.bin [every=K] [max=records] [cap=nodes] [dual=0..3]
 *   in.bin = 28-byte records (a slice of constellations_N21_6...sched394f.bin). dual=1: a free column offered by fewer rows than the best row has candidates is branched on; dual=3: only a column one row offers. With dual= the optimum search is skipped.
 */
#define main cu_main
#include CU
#undef main

static uint32_t *g_rw; static uint64_t g_work, g_cap = 3000000;
#define NA 20
static uint64_t s_dual[NA], s_roots[NA], s_mrv[NA], s_tie[NA], s_opt[NA], s_capped[NA], s_all_roots[NA], s_all_scans[NA], S_scans, S_fruit;
static uint64_t h_ratio[8];
static int o_every = 50, o_dual = 0, o_noopt = 0; static uint64_t c_colbranch, c_commit; static uint64_t g_seq;

/* scan: candidates of every alive row; returns 0 dead, 1 live. cs/js filled (n rows), *mink = fewest candidates */
static int scan(uint64_t dA, uint64_t dB, uint32_t fcol, uint32_t alive, uint32_t *cs, uint32_t *js, uint32_t *n, uint32_t *mink) {
    uint32_t a = alive, once = 0, k = 99, m = 0; int dead = 0;
    while (a) { uint32_t j = mrv_bfind(a); a ^= 1u << j; uint32_t c = mrv_cand(g_rw[j], dA, dB, fcol);
        if (!c) dead = 1; once |= c; uint32_t p = (uint32_t)__builtin_popcount(c); if (p < k) k = p; cs[m] = c; js[m] = j; m++; }
    *n = m; *mink = k;
    if (dead) return 0;
    if (((fcol & ~once) & ~1u) != 0u) return 0;
    return 1;
}
/* mode 0: mrv (lowest slot among the fewest). 1: best among the rows with the fewest. 2: best among all rows. budget: stop at >= budget */
static uint64_t best(uint64_t dA, uint64_t dB, uint32_t fcol, uint32_t alive, int mode, uint64_t budget) {
    uint32_t cs[20], js[20], n, mink;
    g_work++;
    if (!scan(dA, dB, fcol, alive, cs, js, &n, &mink)) return 1;
    if (n <= 2) return 1;
    if (budget <= 1 + (uint64_t)mink) return budget;                 /* every child costs at least one scan */
    /* rows in the order: fewest candidates first, then slot (js ascending is the bfind order: highest slot first -> sort) */
    int ord[20]; for (uint32_t i = 0; i < n; i++) ord[i] = (int)i;
    for (uint32_t i = 0; i < n; i++) for (uint32_t j = i + 1; j < n; j++) {
        uint32_t ki = (uint32_t)__builtin_popcount(cs[ord[i]]) * 32 + js[ord[i]], kj = (uint32_t)__builtin_popcount(cs[ord[j]]) * 32 + js[ord[j]];
        if (kj < ki) { int t = ord[i]; ord[i] = ord[j]; ord[j] = t; } }
    uint64_t bst = budget;
    for (uint32_t x = 0; x < n; x++) {
        const uint32_t i = (uint32_t)ord[x]; const uint32_t k = (uint32_t)__builtin_popcount(cs[i]);
        if (mode == 0 && x > 0) break;
        if (mode == 1 && k > mink) break;
        if (1 + (uint64_t)k >= bst) break;                            /* rows are in ascending k: no later row can do better */
        if (mode >= 2 && g_work > g_cap && x > 0) break;
        const uint32_t pos = g_rw[js[i]] >> 27; uint32_t av = cs[i]; uint64_t cost = 1; uint32_t left = k;
        while (av) { uint32_t b = av & (0u - av); av ^= b; uint32_t bi = mrv_bfind(b); left--;
            if (cost + 1 + left >= bst) { cost = bst; break; }
            cost += best(dA ^ ((uint64_t)1 << (bi + pos)), dB ^ ((uint64_t)1 << (bi + 32u - pos)), fcol ^ b, alive ^ (1u << js[i]), mode, bst - cost - left);
            if (cost + left >= bst) { cost = bst; break; } }
        if (cost < bst) bst = cost;
    }
    if (mode == 3) {
        uint32_t fc = fcol & ~1u;
        while (fc) { uint32_t b = fc & (0u - fc); fc ^= b; uint32_t bi = mrv_bfind(b); uint32_t k = 0; for (uint32_t i = 0; i < n; i++) if (cs[i] & b) k++;
            if (1 + (uint64_t)k >= bst) continue;
            if (g_work > g_cap) break;
            uint64_t cost = 1; uint32_t left = k;
            for (uint32_t i = 0; i < n; i++) if (cs[i] & b) { const uint32_t pos = g_rw[js[i]] >> 27; left--;
                if (cost + 1 + left >= bst) { cost = bst; break; }
                cost += best(dA ^ ((uint64_t)1 << (bi + pos)), dB ^ ((uint64_t)1 << (bi + 32u - pos)), fcol ^ b, alive ^ (1u << js[i]), mode, bst - cost - left);
                if (cost + left >= bst) { cost = bst; break; } }
            if (cost < bst) bst = cost; }
    }
    return bst;
}
typedef struct { uint64_t sol, scans; } sub_t;
static sub_t node(uint64_t dA, uint64_t dB, uint32_t fcol, uint32_t alive) {
    sub_t r = {0, 1}; uint32_t cs[20], js[20], n, mink;
    if (!scan(dA, dB, fcol, alive, cs, js, &n, &mink)) return r;
    uint32_t bi0 = 0, bk = 99 * 32;
    for (uint32_t i = 0; i < n; i++) { uint32_t kk = (uint32_t)__builtin_popcount(cs[i]) * 32 + js[i]; if (kk < bk) { bk = kk; bi0 = i; } }
    const uint32_t row = js[bi0], pos = g_rw[row] >> 27; uint32_t av = cs[bi0];
    if (n == 2) { const uint32_t wo = g_rw[js[1 - bi0]];
        while (av) { uint32_t b = av & (0u - av); av ^= b; uint32_t bi = mrv_bfind(b);
            r.sol += (uint32_t)__builtin_popcount(mrv_cand(wo, dA ^ ((uint64_t)1 << (bi + pos)), dB ^ ((uint64_t)1 << (bi + 32u - pos)), fcol ^ b)); }
        return r; }
    struct { uint64_t dA, dB; uint32_t fcol, alive; uint64_t scans; } br[32]; int nb = 0;
    c_commit++;
    if (o_dual) {   /* the free column offered by the fewest rows, if that beats (1) or at least equals (2) the best row */
        uint32_t fc = fcol & ~1u, bc = 0, bkc = 99; const uint32_t kr = (uint32_t)__builtin_popcount(av);
        while (fc) { uint32_t b = fc & (0u - fc); fc ^= b; uint32_t k = 0; for (uint32_t i = 0; i < n; i++) if (cs[i] & b) k++; if (k < bkc) { bkc = k; bc = b; } }
        if (bc && (bkc < kr || (o_dual == 2 && bkc == kr) || (o_dual == 3 && bkc == 1 && kr > 1) || (o_dual == 4 && bkc + 1 < kr))) if (!(o_dual == 3 && !(bkc == 1 && kr > 1))) {
            c_colbranch++; const uint32_t bi = mrv_bfind(bc);
            for (uint32_t i = 0; i < n; i++) if (cs[i] & bc) { const uint32_t p2 = g_rw[js[i]] >> 27;
                const uint64_t cA = dA ^ ((uint64_t)1 << (bi + p2)), cB = dB ^ ((uint64_t)1 << (bi + 32u - p2));
                sub_t c = node(cA, cB, fcol ^ bc, alive ^ (1u << js[i])); r.sol += c.sol; r.scans += c.scans; }
            return r; } }
    while (av) { uint32_t b = av & (0u - av); av ^= b; uint32_t bi = mrv_bfind(b);
        const uint64_t cA = dA ^ ((uint64_t)1 << (bi + pos)), cB = dB ^ ((uint64_t)1 << (bi + 32u - pos));
        sub_t c = node(cA, cB, fcol ^ b, alive ^ (1u << row));
        r.sol += c.sol; r.scans += c.scans;
        if (c.sol == 0) { br[nb].dA = cA; br[nb].dB = cB; br[nb].fcol = fcol ^ b; br[nb].alive = alive ^ (1u << row); br[nb].scans = c.scans; nb++; } }
    if (r.sol != 0) for (int i = 0; i < nb; i++) {
        const int na = (int)n - 1; s_all_roots[na]++; s_all_scans[na] += br[i].scans;
        if (!o_noopt && br[i].scans >= 2 && (g_seq++ % (uint64_t)o_every) == 0) {
            g_work = 0; uint64_t m0 = best(br[i].dA, br[i].dB, br[i].fcol, br[i].alive, 0, 1u << 30);
            if (m0 != br[i].scans) { fprintf(stderr, "model mismatch %llu %llu\n", (unsigned long long)m0, (unsigned long long)br[i].scans); exit(2); }
            g_work = 0; uint64_t t1 = best(br[i].dA, br[i].dB, br[i].fcol, br[i].alive, 1, m0 + 1);
            g_work = 0; uint64_t o2 = best(br[i].dA, br[i].dB, br[i].fcol, br[i].alive, 2, t1 + 1);
            if (g_work > g_cap) s_capped[na]++;
            g_work = 0; uint64_t o3 = best(br[i].dA, br[i].dB, br[i].fcol, br[i].alive, 3, o2 + 1); s_dual[na] += o3; s_roots[na]++; s_mrv[na] += m0; s_tie[na] += t1; s_opt[na] += o2;
            double q = (double)o2 / (double)m0; int hb = (int)(q * 8.0); if (hb > 7) hb = 7; h_ratio[hb] += m0;
        } }
    return r;
}
int main(int argc, char **argv) {
    int64_t N = atoll(argv[1]); int64_t o_max = -1;
    for (int i = 3; i < argc; i++) { if (!strncmp(argv[i], "every=", 6)) o_every = atoi(argv[i] + 6); else if (!strncmp(argv[i], "dual=", 5)) { o_dual = atoi(argv[i] + 5); o_noopt = 1; } else if (!strncmp(argv[i], "max=", 4)) o_max = atoll(argv[i] + 4); else if (!strncmp(argv[i], "cap=", 4)) g_cap = (uint64_t)atoll(argv[i] + 4); }
    FILE *f = fopen(argv[2], "rb"); if (!f) return 1; fseek(f, 0, SEEK_END); long sz = ftell(f); rewind(f); int64_t m = sz / 28; if (o_max >= 0 && o_max < m) m = o_max;
    uint32_t *d = (uint32_t*)malloc((size_t)m * 28); if (fread(d, 28, (size_t)m, f) != (size_t)m) return 1; fclose(f);
    uint32_t bm = (uint32_t)((1ULL << N) - 1), n4 = (uint32_t)(1ULL << (N - 4)); uint64_t total = 0;
    for (int64_t i = 0; i < m; i++) { const uint32_t *r = d + 7 * i; uint32_t rw[QMRV_SLOTS]; memset(rw, 0, sizeof rw); uint32_t nrows = 0, imm = 0; uint64_t v = 0;
        const uint32_t root_a = r[4] & bm;
        if (root_a) { uint32_t rc = qmrv_rows(r[0], r[1], r[2], root_a, r[3], r[5], META_NEXT, bm, n4, rw, &nrows, &imm);
            if (rc == 1u) { g_rw = rw; uint32_t al = 0; for (uint32_t dd = 0; dd < nrows; dd++) al |= 1u << QMRV_SLOT((int)dd); sub_t s = node(0, 0, bm & ~r[2], al); v = s.sol; S_scans += s.scans; } else v = imm; }
        total += v * r[6]; }
    printf("[proof] N=%lld records=%lld total_sum=%llu scans=%llu every=%d cap=%llu\n", (long long)N, (long long)m, (unsigned long long)total, (unsigned long long)S_scans, o_every, (unsigned long long)g_cap);
    printf("[proof] dual=%d commits=%llu column_branches=%llu\n", o_dual, (unsigned long long)c_commit, (unsigned long long)c_colbranch); if (o_noopt) return 0;
    printf("rows  barren_roots  scans_in  %%ofall | sampled   mrv_scans   tie_best    ratio | all_rows   ratio  capped\n");
    uint64_t A = 0, B = 0, C = 0, R = 0, AS = 0, D = 0;
    for (int n = NA - 1; n >= 2; n--) if (s_all_roots[n]) { A += s_mrv[n]; B += s_tie[n]; C += s_opt[n]; R += s_roots[n]; AS += s_all_scans[n];
        printf("%3d %12llu %10llu %6.1f | %7llu %11llu %10llu %7.3f | %10llu %6.3f %6llu\n", n, (unsigned long long)s_all_roots[n], (unsigned long long)s_all_scans[n], 100.0 * (double)s_all_scans[n] / (double)S_scans,
            (unsigned long long)s_roots[n], (unsigned long long)s_mrv[n], (unsigned long long)s_tie[n], s_mrv[n] ? (double)s_tie[n] / (double)s_mrv[n] : 0.0,
            (unsigned long long)s_opt[n], s_mrv[n] ? (double)s_opt[n] / (double)s_mrv[n] : 0.0, (unsigned long long)s_capped[n]); printf("      rows+columns %llu %.3f\n", (unsigned long long)s_dual[n], s_mrv[n] ? (double)s_dual[n] / (double)s_mrv[n] : 0.0); D += s_dual[n]; }
    printf("all %12s %10llu %6.1f | %7llu %11llu %10llu %7.3f | %10llu %6.3f\n", "", (unsigned long long)AS, 100.0 * (double)AS / (double)S_scans, (unsigned long long)R, (unsigned long long)A, (unsigned long long)B, (double)B / (double)A, (unsigned long long)C, (double)C / (double)A); printf("rows+columns, all: %llu %.3f\n", (unsigned long long)D, (double)D / (double)A);
    printf("share of the sampled mrv scans by (optimum / mrv), eighths:"); for (int i = 0; i < 8; i++) printf(" %.1f%%", 100.0 * (double)h_ratio[i] / (double)A); printf("\n");
    return 0;
}
