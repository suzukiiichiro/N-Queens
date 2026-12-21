/*
 * 470_plain_count.c -- a count for a start record that shares nothing with the .py's search or with the kernel.
 *
 * It is the .py's PRESET recursion (set_pre_queens: one row after the other, the rows of the border queens k and l skipped, the
 * border queens' diagonals taken from LD / RD by their formulas each row) simply carried on to the last row.
 * No function ids, no marks, no jmark, no look-ahead, no 32-bit words, no build_soa_for_range.
 * 469 found with it that the records of the functions 8 .. 11 count too many boards (the reference 470_ref_dfs.c, a port of
 * dfs_iter, has the same fault: it copies the .py).
 *
 * Input: the lines 470_gen_sample.py writes beside a sample (<sample>.plain):  N ld rd col row k l LD RD w
 * Output: one u64 a line = count * w (the kernel's results format), so that  cmp  compares it with the kernel's results.
 *
 *   gcc -O3 -march=native -fopenmp -o 470_plain_count 470_plain_count.c
 *   ./470_plain_count <lines.plain> <out_results.bin>
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct { int N, row, k, l; uint64_t ld, rd, col, LD, RD, w; } rec_t;

static uint64_t walk(const rec_t *r, uint64_t ld, uint64_t rd, uint64_t col, int row) {
    if (row == r->N - 1) return 1;
    if (row == r->k || row == r->l) return walk(r, ld << 1, rd >> 1, col, row + 1);
    uint64_t fr = ~(ld | rd | col | (r->LD >> (r->N - 1 - row)) | (r->RD << (r->N - 1 - row))) & ((1ull << r->N) - 1ull), t = 0;
    while (fr) { const uint64_t b = fr & (0 - fr); fr &= fr - 1; t += walk(r, (ld | b) << 1, (rd | b) >> 1, col | b, row + 1); }
    return t;
}

int main(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr, "Usage: %s <lines.plain> <out_results.bin>\n", argv[0]); return 1; }
    FILE *fi = fopen(argv[1], "r");
    if (!fi) { perror(argv[1]); return 1; }
    long cap = 1024, m = 0; rec_t *rs = (rec_t *)malloc((size_t)cap * sizeof(rec_t));
    unsigned long long ld, rd, col, LD, RD, w; int N, row, k, l;
    while (fscanf(fi, "%d %llu %llu %llu %d %d %d %llu %llu %llu", &N, &ld, &rd, &col, &row, &k, &l, &LD, &RD, &w) == 10) {
        if (m == cap) { cap *= 2; rs = (rec_t *)realloc(rs, (size_t)cap * sizeof(rec_t)); }
        if (N < 5 || N > 32) { fprintf(stderr, "line %ld: N=%d\n", m, N); return 1; }
        rs[m++] = (rec_t){N, row, k, l, ld, rd, col, LD, RD, w};
    }
    fclose(fi);
    uint64_t *out = (uint64_t *)calloc((size_t)(m ? m : 1), 8), total = 0;
    #pragma omp parallel for schedule(dynamic, 1) reduction(+:total)
    for (long i = 0; i < m; i++) { out[i] = walk(&rs[i], rs[i].ld, rs[i].rd, rs[i].col, rs[i].row) * rs[i].w; total += out[i]; }
    FILE *fo = fopen(argv[2], "wb");
    if (!fo || fwrite(out, 8, (size_t)m, fo) != (size_t)m) { fprintf(stderr, "write failed\n"); return 1; }
    fclose(fo);
    printf("[plain-count-done] records=%ld total_sum=%llu out=%s\n", m, (unsigned long long)total, argv[2]);
    return 0;
}
