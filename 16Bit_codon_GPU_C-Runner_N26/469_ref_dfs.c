/*
 * 469_ref_dfs.c -- reference count for N = 26 (and any N <= 27), written apart from the kernel.
 *
 * A plain port of the .py's dfs_iter(): the 28 functions, one row at a time, an explicit stack, 64-bit masks. No row choice,
 * no shared queue, no packed frames, no closed forms -- nothing of process_queue_mrv. It reads the kernel's input (28-byte
 * SoA7 records: ld rd col ctrl0 free markctrl w_lo) and writes the kernel's output (one u64 a record = count * w).
 *
 *   gcc -O3 -march=native -fopenmp -o 469_ref_dfs 469_ref_dfs.c
 *   ./469_ref_dfs <N> <in_soa7.bin> <out_results.bin>
 *   cmp out_results.bin kernel_results.bin
 *
 * Slow on purpose (about 1e8 nodes a second a core): it is for samples of some tens of records.
 * 469: it copies dfs_iter, so it shares the fault of the functions 8 .. 11 (they never set queen j's second diagonal).
 * 469_plain_count.c is the count that shares nothing with the .py's search.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/* func_meta of the .py: next function, pattern, look-ahead flag */
static const int META[28][3] = {
    {1,0,0},{2,1,0},{3,3,1},{3,5,1},{2,2,0},{6,0,0},{2,1,0},{2,2,0},{0,4,1},{4,4,1},{5,4,1},{7,4,1},
    {13,0,0},{14,1,0},{14,5,1},{14,2,0},{17,0,0},{14,1,0},{14,2,0},{20,0,0},{21,1,0},{21,5,1},{21,2,0},
    {25,0,0},{21,2,0},{21,1,0},{26,5,1},{26,0,0}};
/* FUNC_CATEGORY by function id: 3 -> blockK = 1 << (N-3), 4 -> 1 << (N-4) */
static const int CAT[28]    = {3,0,0,0,4,0,3,3,0,0,0,0,3,0,0,4,0,3,3,3,0,0,4,0,3,3,0,3};
static const int BLOCKL[28] = {0,1,0,0,1,1,0,2,0,0,0,0,0,1,0,1,1,0,2,0,0,0,1,1,2,0,0,0};

typedef struct { uint64_t ld, rd, col, free; int fid, row; } frame_t;

static uint64_t dfs_iter(int N, int fid0, uint64_t ld0, uint64_t rd0, uint64_t col0, int row0, uint64_t free0,
                         int jmark, int endmark, int mark1, int mark2) {
    const uint64_t board = (1ull << N) - 1ull;
    uint64_t total = 0;
    static _Thread_local frame_t st[32 * 32];
    int sp = 0;
    st[sp++] = (frame_t){ld0, rd0, col0, free0, fid0, row0};
    while (sp) {
        frame_t f = st[--sp];
        uint64_t ld = f.ld, rd = f.rd, col = f.col, avail = f.free;
        int fid = f.fid, row = f.row;
        if (!avail) continue;
        const int next = META[fid][0], ptn = META[fid][1], aflag = META[fid][2];
        if (ptn == 5 && row == endmark) {
            if (fid == 14) total += (avail >> 1) ? 1 : 0; else total += 1;
            continue;
        }
        int step = 1, add1 = 0, row_step = row + 1, use_blocks = 0, use_future = (aflag == 1), lnext = fid;
        uint64_t bK = 0, bL = 0;
        if (ptn == 0 || ptn == 1 || ptn == 2) {
            const int at_mark = (ptn == 0 || ptn == 2) ? (row == mark1) : (row == mark2);
            if (at_mark && avail) {
                step = (ptn == 0 || ptn == 1) ? 2 : 3;
                add1 = (ptn == 1 && fid == 20) ? 1 : 0;
                row_step = row + step;
                bK = (CAT[fid] == 3) ? (1ull << (N - 3)) : (CAT[fid] == 4) ? (1ull << (N - 4)) : 0ull;
                bL = (uint64_t)BLOCKL[fid];
                use_blocks = 1; use_future = 0; lnext = next;
            }
        } else if (ptn == 3 && row == jmark) {
            avail &= ~1ull; ld |= 1ull; lnext = next;
            if (!avail) continue;
        } else if (ptn == 4 && row == mark1) {
            st[sp++] = (frame_t){ld, rd, col, avail, next, row};
            continue;
        }
        if (use_blocks) {
            while (avail) {
                const uint64_t bit = avail & (0 - avail); avail &= avail - 1;
                const uint64_t nld = ((ld | bit) << step) | (uint64_t)add1 | bL, nrd = ((rd | bit) >> step) | bK, ncol = col | bit;
                const uint64_t nf = board & ~(nld | nrd | ncol);
                if (nf) st[sp++] = (frame_t){nld, nrd, ncol, nf, lnext, row_step};
            }
            continue;
        }
        const int look = use_future && !(row_step >= endmark);
        while (avail) {
            const uint64_t bit = avail & (0 - avail); avail &= avail - 1;
            const uint64_t nld = (ld | bit) << 1, nrd = (rd | bit) >> 1, ncol = col | bit;
            const uint64_t nf = board & ~(nld | nrd | ncol);
            if (!nf) continue;
            if (look && !(board & ~((nld << 1) | (nrd >> 1) | ncol))) continue;
            st[sp++] = (frame_t){nld, nrd, ncol, nf, lnext, row_step};
        }
    }
    return total;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "Usage: %s <N> <in_soa7_bin> <out_results_bin>\n", argv[0]); return 1; }
    const int N = atoi(argv[1]);
    if (N < 5 || N > 27) { fprintf(stderr, "N must be 5 .. 27\n"); return 1; }
    FILE *fi = fopen(argv[2], "rb");
    if (!fi) { perror(argv[2]); return 1; }
    fseek(fi, 0, SEEK_END); const long sz = ftell(fi); fseek(fi, 0, SEEK_SET);
    if (sz <= 0 || sz % 28) { fprintf(stderr, "%s: size %ld is not a multiple of 28\n", argv[2], sz); return 1; }
    const long m = sz / 28;
    uint32_t *in = (uint32_t *)malloc((size_t)sz);
    uint64_t *out = (uint64_t *)calloc((size_t)m, 8);
    if (!in || !out || fread(in, 28, (size_t)m, fi) != (size_t)m) { fprintf(stderr, "read failed\n"); return 1; }
    fclose(fi);
    uint64_t total = 0;
    #pragma omp parallel for schedule(dynamic, 1) reduction(+:total)
    for (long i = 0; i < m; i++) {
        const uint32_t *r = in + 7 * i;
        const uint32_t ctrl0 = r[3], mk = r[5];
        const uint64_t c = dfs_iter(N, (int)(ctrl0 & 31u), r[0], r[1], r[2], (int)((ctrl0 >> 5) & 31u), r[4],
                                    (int)(mk & 31u), (int)((mk >> 5) & 31u), (int)((mk >> 10) & 31u), (int)((mk >> 15) & 31u));
        out[i] = c * (uint64_t)r[6];
        total += out[i];
    }
    FILE *fo = fopen(argv[3], "wb");
    if (!fo || fwrite(out, 8, (size_t)m, fo) != (size_t)m) { fprintf(stderr, "write failed\n"); return 1; }
    fclose(fo);
    printf("[ref-dfs-done] N=%d records=%ld total_sum=%llu out=%s\n", N, m, (unsigned long long)total, argv[3]);
    return 0;
}
