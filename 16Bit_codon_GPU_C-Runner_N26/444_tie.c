/* 444_tie.c (CPU exploration of 444) -- scans of the qmrv search when the tie among the rows with the fewest candidates is broken by a DYNAMIC rule.
 * gcc -O2 -DCU='"443_kernel_maxd16.cu"' -o 444_tie 444_tie.c -lm ; ./444_tie N in.bin rule [mink]   (rule 0 = the lowest slot = production; the rule is used when the fewest count >= mink)
 */
#define main cu_main
#include CU
#undef main
static uint32_t *g_rw; static int o_rule, o_mink = 1; static uint64_t S_scans, S_commit, S_filt; static uint32_t g_u;
static uint32_t g_un;
static int scan(uint64_t dA, uint64_t dB, uint32_t fcol, uint32_t alive, uint32_t *cs, uint32_t *js, uint32_t *n, uint32_t *mink) {
    uint32_t a = alive, once = 0, twice = 0, k = 99, m = 0; int dead = 0;
    while (a) { uint32_t j = mrv_bfind(a); a ^= 1u << j; uint32_t c = mrv_cand(g_rw[j], dA, dB, fcol); if (!c) dead = 1; twice |= once & c; once |= c; if (o_rule == 20 && (c & g_u & fcol)) { c &= g_u; S_filt++; if (c & (c - 1u)) dead = 1; } uint32_t p = (uint32_t)__builtin_popcount(c); if (p < k) k = p; cs[m] = c; js[m] = j; m++; }
    *n = m; *mink = k; g_un = once & ~twice & ~1u; if (dead) return 0; if (((fcol & ~once) & ~1u) != 0u) return 0; if (o_rule == 21) { k = 99; for (uint32_t i = 0; i < m; i++) { if (cs[i] & g_un) { cs[i] &= g_un; if (cs[i] & (cs[i] - 1u)) return 0; } uint32_t p = (uint32_t)__builtin_popcount(cs[i]); if (p < k) k = p; } *mink = k; } return 1; }
static int dead_after(uint64_t dA, uint64_t dB, uint32_t fcol, const uint32_t *js, uint32_t n, uint32_t skip) { uint32_t once = 0;
    for (uint32_t i = 0; i < n; i++) if (i != skip) { uint32_t c = mrv_cand(g_rw[js[i]], dA, dB, fcol); if (!c) return 1; once |= c; } return ((fcol & ~once) & ~1u) != 0u; }
static uint64_t node(uint64_t dA, uint64_t dB, uint32_t fcol, uint32_t alive, int lastpos) {
    uint32_t cs[20], js[20], n, mink; S_scans++;
    if (!scan(dA, dB, fcol, alive, cs, js, &n, &mink)) return 0;
    const uint32_t my_u = g_un;
    int best = -1; int64_t bs = 0; int pmin = 99, pmax = -1;
    for (uint32_t i = 0; i < n; i++) { int p = (int)(g_rw[js[i]] >> 27); if (p < pmin) pmin = p; if (p > pmax) pmax = p; }
    for (uint32_t i = 0; i < n; i++) if ((uint32_t)__builtin_popcount(cs[i]) == mink) { int64_t s = 0; const int p = (int)(g_rw[js[i]] >> 27);
        const int rule = (mink >= (uint32_t)o_mink) ? o_rule : 0;
        switch (rule) {
        case 0: s = 0; break;
        case 1: { int v = 2 * p - (pmin + pmax); s = v < 0 ? -v : v; } break;
        case 2: { int v = p - lastpos; s = (lastpos < 0) ? 0 : (v < 0 ? -v : v); } break;
        case 3: { int v = p - lastpos; s = (lastpos < 0) ? 0 : -(v < 0 ? -v : v); } break;
        case 5: case 6: { uint32_t c = cs[i]; while (c) { uint32_t b = c & (0u - c); c ^= b; for (uint32_t e = 0; e < n; e++) if (e != i && (cs[e] & b)) s++; } if (rule == 6) s = -s; } break;
        case 7: case 8: case 9: { /* one step ahead: 7 = most children dead at once; 8 = most candidates removed from the other rows; 9 = fewest candidates left in the tightest other row */
            uint32_t c = cs[i]; while (c) { uint32_t b = c & (0u - c); c ^= b; uint32_t bi = mrv_bfind(b); const uint64_t cA = dA ^ ((uint64_t)1 << (bi + p)), cB = dB ^ ((uint64_t)1 << (bi + 32u - p));
                if (rule == 7) s -= dead_after(cA, cB, fcol ^ b, js, n, i);
                else { int tight = 99; for (uint32_t e = 0; e < n; e++) if (e != i) { int q = __builtin_popcount(mrv_cand(g_rw[js[e]], cA, cB, fcol ^ b)); if (rule == 8) s += q; if (q < tight) tight = q; } if (rule == 9) s += tight; } } } break;
        case 10: s = -(int64_t)i; break;   /* the highest slot (a control) */
        }
        s = s * 64 + (int64_t)js[i];
        if (best < 0 || s < bs) { best = (int)i; bs = s; } }
    const uint32_t row = js[best], pos = g_rw[row] >> 27; uint32_t av = cs[best]; uint64_t sol = 0;
    if (n == 2) { const uint32_t wo = g_rw[js[1 - best]];
        while (av) { uint32_t b = av & (0u - av); av ^= b; uint32_t bi = mrv_bfind(b); sol += (uint32_t)__builtin_popcount(mrv_cand(wo, dA ^ ((uint64_t)1 << (bi + pos)), dB ^ ((uint64_t)1 << (bi + 32u - pos)), fcol ^ b)); }
        return sol; }
    S_commit++;
    while (av) { uint32_t b = av & (0u - av); av ^= b; uint32_t bi = mrv_bfind(b);
        g_u = my_u; sol += node(dA ^ ((uint64_t)1 << (bi + pos)), dB ^ ((uint64_t)1 << (bi + 32u - pos)), fcol ^ b, alive ^ (1u << row), (int)pos); }
    return sol; }
int main(int argc, char **argv) {
    int64_t N = atoll(argv[1]); o_rule = atoi(argv[3]); if (argc > 4) o_mink = atoi(argv[4]);
    FILE *f = fopen(argv[2], "rb"); if (!f) return 1; fseek(f, 0, SEEK_END); long sz = ftell(f); rewind(f); int64_t m = sz / 28;
    uint32_t *d = (uint32_t*)malloc((size_t)m * 28); if (fread(d, 28, (size_t)m, f) != (size_t)m) return 1; fclose(f);
    uint32_t bm = (uint32_t)((1ULL << N) - 1), n4 = (uint32_t)(1ULL << (N - 4)); uint64_t total = 0;
    for (int64_t i = 0; i < m; i++) { const uint32_t *r = d + 7 * i; uint32_t rw[QMRV_SLOTS]; memset(rw, 0, sizeof rw); uint32_t nrows = 0, imm = 0; uint64_t v = 0; const uint32_t root_a = r[4] & bm;
        if (root_a) { uint32_t rc = qmrv_rows(r[0], r[1], r[2], root_a, r[3], r[5], META_NEXT, bm, n4, rw, &nrows, &imm);
            if (rc == 1u) { g_rw = rw; uint32_t al = 0; for (uint32_t dd = 0; dd < nrows; dd++) al |= 1u << QMRV_SLOT((int)dd); g_u = 0; v = node(0, 0, bm & ~r[2], al, -1); } else v = imm; }
        total += v * r[6]; }
    printf("[tie] N=%lld records=%lld rule=%d mink=%d total_sum=%llu scans=%llu commits=%llu\n", (long long)N, (long long)m, o_rule, o_mink, (unsigned long long)total, (unsigned long long)S_scans, (unsigned long long)S_commit);
    return 0; }
