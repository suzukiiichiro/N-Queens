/*
 * 470_count_records.c -- how many records the .py's generator makes, without making them.
 *
 * The .py's preset recursion (set_pre_queens with preset_queens >= 7: no cache, no signature prune) for every start
 * constellation on stdin; a record is a leaf (queens == preset), and all that the rest of the pipeline needs to know of it
 * besides its bits is its start row. So the leaves are only COUNTED, by start row. The last level is not walked: the
 * children of a node with preset - 1 queens all start at the same row, popcount(free) of them.
 *
 *   stdin : one line a start constellation:  i j k l preset     (470_sc_list.py writes them, with the .py's own functions)
 *   stdout: i j k l preset  row:count row:count ...
 *
 *   gcc -O3 -march=native -fopenmp -o 470_count_records 470_count_records.c
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { int N, k, l, pq; uint64_t LD, RD, mask; uint64_t cnt[64]; } ctx_t;

static inline int next_row(const ctx_t *c, int row) { while (row == c->k || row == c->l) row++; return row; }

static void rec(ctx_t *c, uint64_t ld, uint64_t rd, uint64_t col, int row, int queens) {
    while (row == c->k || row == c->l) { ld <<= 1; rd >>= 1; row++; }
    if (queens == c->pq) { c->cnt[row]++; return; }
    if (row > c->N - 1) return;
    uint64_t fr = ~(ld | rd | col | (c->LD >> (c->N - 1 - row)) | (c->RD << (c->N - 1 - row))) & c->mask;
    if (queens == c->pq - 1) { c->cnt[next_row(c, row + 1)] += (uint64_t)__builtin_popcountll(fr); return; }
    while (fr) { const uint64_t b = fr & (0 - fr); fr &= fr - 1; rec(c, (ld | b) << 1, (rd | b) >> 1, col | b, row + 1, queens + 1); }
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "Usage: %s <N>  < sc_list\n", argv[0]); return 1; }
    const int N = atoi(argv[1]);
    if (N < 5 || N > 31) { fprintf(stderr, "N must be 5 .. 31\n"); return 1; }
    int cap = 1024, m = 0; int (*sc)[5] = malloc((size_t)cap * sizeof *sc);
    while (scanf("%d %d %d %d %d", &sc[m][0], &sc[m][1], &sc[m][2], &sc[m][3], &sc[m][4]) == 5) { if (++m == cap) { cap *= 2; sc = realloc(sc, (size_t)cap * sizeof *sc); } }
    uint64_t (*out)[64] = calloc((size_t)(m ? m : 1), sizeof *out);
    #pragma omp parallel for schedule(dynamic, 1)
    for (int t = 0; t < m; t++) {
        const int i = sc[t][0], j = sc[t][1], k = sc[t][2], l = sc[t][3];
        const uint64_t L = 1ull << (N - 1), Lj = L >> j, Li = L >> i, Ll = L >> l;
        ctx_t c; memset(&c, 0, sizeof c);
        c.N = N; c.k = k; c.l = l; c.pq = sc[t][4]; c.mask = (1ull << N) - 1ull; c.LD = Lj | Ll; c.RD = Lj | (1ull << k);
        const uint64_t ld = ((i > 0) ? (L >> (i - 1)) : 0ull) | (1ull << (N - k)), rd = (L >> (i + 1)) | (1ull << (l - 1)), col = 1ull | L | Li | Lj;
        rec(&c, ld, rd, col, 1, (j == N - 1) ? 3 : 4);
        memcpy(out[t], c.cnt, sizeof c.cnt);
    }
    for (int t = 0; t < m; t++) {
        printf("%d %d %d %d %d", sc[t][0], sc[t][1], sc[t][2], sc[t][3], sc[t][4]);
        for (int r = 0; r < 64; r++) if (out[t][r]) printf(" %d:%llu", r, (unsigned long long)out[t][r]);
        printf("\n");
    }
    return 0;
}
