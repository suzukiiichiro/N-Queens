/* 439_static.c (CPU exploration of 439): are the static row words of a record just "not attacked by the pre-placed queens"?
 * I.e. is there (dA0, dB0) with  rw[j] & F == F & ~((dA0 >> q) | ((dB0 << q) >> 32))  for every row j (q = its pos), F = free columns?
 * gcc -O2 -DCU='"439_kernel_maxd16.cu"' -o 439_static 439_static.c -lm ;  ./439_static N in.bin
 * If so the row table is redundant: the search could start from (dA0, dB0, F) and needs only the row positions. */
#define main cu_main
#include CU
#undef main
int main(int argc, char **argv) {
    int64_t N = atoll(argv[1]); FILE *f = fopen(argv[2], "rb"); if (!f) return 1; fseek(f, 0, SEEK_END); long sz = ftell(f); rewind(f); int64_t m = sz / 28;
    uint32_t *d = (uint32_t*)malloc((size_t)m * 28); if (fread(d, 28, (size_t)m, f) != (size_t)m) return 1; fclose(f);
    uint32_t bm = (uint32_t)((1ULL << N) - 1), n4 = (uint32_t)(1ULL << (N - 4)); int64_t ok = 0, bad = 0, searched = 0, dup = 0; uint64_t extra = 0; (void)argc;
    for (int64_t i = 0; i < m; i++) { const uint32_t *r = d + 7 * i; uint32_t rw[QMRV_SLOTS]; memset(rw, 0, sizeof rw); uint32_t nrows = 0, imm = 0; const uint32_t root_a = r[4] & bm; if (!root_a) continue;
        if (qmrv_rows(r[0], r[1], r[2], root_a, r[3], r[5], META_NEXT, bm, n4, rw, &nrows, &imm) != 1u) continue;
        searched++; const uint32_t F = bm & ~r[2]; uint64_t fA = 0, fB = 0; uint32_t seen = 0; int dd = 0;   /* diagonals that hold a free cell cannot be blocked */
        for (uint32_t s = 0; s < nrows; s++) { const uint32_t w = rw[QMRV_SLOT((int)s)], q = w >> 27, c = w & F; if (seen & (1u << q)) dd = 1; seen |= 1u << q;
            fA |= (uint64_t)c << q; fB |= (uint64_t)c << (32u - q); }
        dup += dd; const uint64_t dA0 = ~fA, dB0 = ~fB; int good = 1;
        for (uint32_t s = 0; s < nrows; s++) { const uint32_t w = rw[QMRV_SLOT((int)s)], q = w >> 27;
            const uint32_t c2 = F & ~((uint32_t)(dA0 >> q) | (uint32_t)((dB0 << q) >> 32));
            if (c2 != (w & F)) { good = 0; extra += (uint64_t)__builtin_popcount(c2 ^ (w & F)); } if ((w & 0x07FFFFFFu) & ~F) good = 0; }
        if (good) ok++; else bad++; }
    printf("[static] N=%lld records=%lld searched=%lld  table == masks: %lld  not: %lld (cells that differ %llu)  records with two rows at one pos: %lld\n", (long long)N, (long long)m, (long long)searched, (long long)ok, (long long)bad, (unsigned long long)extra, (long long)dup);
    return 0; }
