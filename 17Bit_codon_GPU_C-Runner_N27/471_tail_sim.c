/*
 * 471_tail_sim.c -- the shared queue of the kernel, replayed on the CPU from the per-record results of a finished run. No GPU.
 *
 * WHAT IT MODELS. One chunk of a chunked run is one launch: THREADS threads (71,680) in warps of WARP (32). A thread takes the
 * next record of the chunk file when its own is done (the shared counter), and stops when the file is used up. A record costs
 *     trips = A + B * (its result)          (A, B from records counted on the CPU; 470: 1.48e8 + 1.963 x over 25 classes)
 * and every thread of a running warp does trips at the same rate. A warp runs until its LAST thread has stopped; while it runs,
 * its stopped threads are waste. Once warps have stopped, the ones left get the GPU's time: the rate of a thread is
 *     r(W) = r_full * min(RMAX, warps / W)   (RMAX about 3: one warp alone did 2,150 trips a ms a thread in 470's K27, 2,332 in
 *                                             469's K26; the full grid does about 712)
 * So the time of a chunk = (trips until the queue is empty) + the tail, and what a chunk loses is
 *     idle = its time - (the sum of its trips) / THREADS.
 * Times are printed in "trips of one thread at the full rate"; the wrapper turns them into hours.
 *
 * WHAT IT COMPARES. The order of the records INSIDE a chunk (the chunk still holds the same records):
 *     asis        the file's order (what 469 / 470 run)
 *     sort        the largest first, by a key
 *     small       the smallest Q percent of the chunk (by a key) moved to its end, the largest of them first; the others stay
 * and the key: true (the record's own result: not known before a run), look (the look-ahead count of mode "pred": the number
 * of search nodes L rows below the record's first row -- known from the record alone), free (the candidates of the first row),
 * cls (the mean result of the record's class = function id and start row; a class's mean can be had from a sample),
 * clslook (the class's mean result x the record's look-ahead count / the class's mean look-ahead count).
 * And the number of chunks K (fewer chunks = fewer tails).
 *
 *   gcc -O3 -march=native -fopenmp -o 471_tail_sim 471_tail_sim.c -lm
 *   ./471_tail_sim pred <N> <in_soa7.bin> <out_pred_u32.bin> <L>
 *   ./471_tail_sim sim <in_soa7.bin> <results_u64.bin> <pred_u32.bin|-> <K> <asis|sort|small> <true|look|free|cls|clslook> <Q> <A> <B> [THREADS WARP RMAX]
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------------------------------------------------------------- pred: 469_ref_dfs.c's dfs_iter, stopped L rows down */
static const int META[28][3] = {
    {1,0,0},{2,1,0},{3,3,1},{3,5,1},{2,2,0},{6,0,0},{2,1,0},{2,2,0},{0,4,1},{4,4,1},{5,4,1},{7,4,1},
    {13,0,0},{14,1,0},{14,5,1},{14,2,0},{17,0,0},{14,1,0},{14,2,0},{20,0,0},{21,1,0},{21,5,1},{21,2,0},
    {25,0,0},{21,2,0},{21,1,0},{26,5,1},{26,0,0}};
static const int CAT[28]    = {3,0,0,0,4,0,3,3,0,0,0,0,3,0,0,4,0,3,3,3,0,0,4,0,3,3,0,3};
static const int BLOCKL[28] = {0,1,0,0,1,1,0,2,0,0,0,0,0,1,0,1,1,0,2,0,0,0,1,1,2,0,0,0};
typedef struct { uint64_t ld, rd, col, free; int fid, row, depth; } frame_t;

static uint32_t look(int N, int L, int fid0, uint64_t ld0, uint64_t rd0, uint64_t col0, int row0, uint64_t free0, int jmark, int endmark, int mark1, int mark2) {
    const uint64_t board = (1ull << N) - 1ull;
    uint64_t count = 0;
    frame_t st[32 * 32];
    int sp = 0;
    st[sp++] = (frame_t){ld0, rd0, col0, free0, fid0, row0, 0};
    while (sp) {
        frame_t f = st[--sp];
        uint64_t ld = f.ld, rd = f.rd, col = f.col, avail = f.free;
        int fid = f.fid, row = f.row;
        if (!avail) continue;
        if (f.depth >= L) { count++; continue; }
        const int next = META[fid][0], ptn = META[fid][1], aflag = META[fid][2];
        if (ptn == 5 && row == endmark) { count++; continue; }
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
            st[sp++] = (frame_t){ld, rd, col, avail, next, row, f.depth};
            continue;
        }
        if (use_blocks) {
            while (avail) {
                const uint64_t bit = avail & (0 - avail); avail &= avail - 1;
                const uint64_t nld = ((ld | bit) << step) | (uint64_t)add1 | bL, nrd = ((rd | bit) >> step) | bK, ncol = col | bit;
                const uint64_t nf = board & ~(nld | nrd | ncol);
                if (nf) st[sp++] = (frame_t){nld, nrd, ncol, nf, lnext, row_step, f.depth + 1};
            }
            continue;
        }
        const int lookf = use_future && !(row_step >= endmark);
        while (avail) {
            const uint64_t bit = avail & (0 - avail); avail &= avail - 1;
            const uint64_t nld = (ld | bit) << 1, nrd = (rd | bit) >> 1, ncol = col | bit;
            const uint64_t nf = board & ~(nld | nrd | ncol);
            if (!nf) continue;
            if (lookf && !(board & ~((nld << 1) | (nrd >> 1) | ncol))) continue;
            st[sp++] = (frame_t){nld, nrd, ncol, nf, lnext, row_step, f.depth + 1};
        }
    }
    return count > 0xFFFFFFFFull ? 0xFFFFFFFFu : (uint32_t)count;
}

static long file_records(const char *p, long rec) {
    FILE *f = fopen(p, "rb"); if (!f) { perror(p); exit(1); }
    fseek(f, 0, SEEK_END); const long sz = ftell(f); fclose(f);
    if (sz <= 0 || sz % rec) { fprintf(stderr, "%s: size %ld is not a multiple of %ld\n", p, sz, rec); exit(1); }
    return sz / rec;
}
static void read_at(const char *p, long off, void *buf, size_t n) {
    FILE *f = fopen(p, "rb"); if (!f) { perror(p); exit(1); }
    if (fseek(f, off, SEEK_SET) || fread(buf, 1, n, f) != n) { fprintf(stderr, "%s: short read at %ld\n", p, off); exit(1); }
    fclose(f);
}

static int mode_pred(int argc, char **argv) {
    if (argc != 6) { fprintf(stderr, "Usage: %s pred <N> <in_soa7.bin> <out_pred_u32.bin> <L>\n", argv[0]); return 1; }
    const int N = atoi(argv[2]), L = atoi(argv[5]);
    const long m = file_records(argv[3], 28), BLK = 1 << 20;
    FILE *fo = fopen(argv[4], "wb"); if (!fo) { perror(argv[4]); return 1; }
    uint32_t *in = malloc((size_t)BLK * 28), *out = malloc((size_t)BLK * 4);
    for (long base = 0; base < m; base += BLK) {
        const long n = (m - base < BLK) ? m - base : BLK;
        read_at(argv[3], base * 28, in, (size_t)n * 28);
        #pragma omp parallel for schedule(dynamic, 4096)
        for (long i = 0; i < n; i++) {
            const uint32_t *r = in + 7 * i; const uint32_t c0 = r[3], mk = r[5];
            out[i] = look(N, L, (int)(c0 & 31u), r[0], r[1], r[2], (int)((c0 >> 5) & 31u), r[4], (int)(mk & 31u), (int)((mk >> 5) & 31u), (int)((mk >> 10) & 31u), (int)((mk >> 15) & 31u));
        }
        if (fwrite(out, 4, (size_t)n, fo) != (size_t)n) { fprintf(stderr, "write failed\n"); return 1; }
    }
    fclose(fo);
    printf("[pred-done] N=%d records=%ld L=%d out=%s\n", N, m, L, argv[4]);
    return 0;
}

/* ---------------------------------------------------------------- sim */
typedef struct { double t; int th; } hent_t;
static void sift_down(hent_t *h, int n, int i) {
    for (;;) { int l = 2 * i + 1, r = l + 1, s = i; if (l < n && h[l].t < h[s].t) s = l; if (r < n && h[r].t < h[s].t) s = r; if (s == i) return; hent_t x = h[i]; h[i] = h[s]; h[s] = x; i = s; }
}
static int cmp_dbl(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
typedef struct { double key; uint32_t idx; } kent_t;
static int cmp_key_desc(const void *a, const void *b) { const kent_t *x = a, *y = b; if (x->key != y->key) return (x->key < y->key) - (x->key > y->key); return (x->idx > y->idx) - (x->idx < y->idx); }

typedef struct { long records; double trips, tq, span, t95, t_last5; } res_t;

/* one chunk: trips[order[i]] taken in the order i = 0, 1, ... by `threads` threads */
static res_t sim_chunk(const double *trips, const uint32_t *order, long n, int threads, int warp, double rmax) {
    const int warps = (threads + warp - 1) / warp;
    hent_t *h = malloc((size_t)threads * sizeof *h); double *done = malloc((size_t)threads * sizeof *done), *wlast = calloc((size_t)warps, sizeof *wlast);
    long next = 0; int hn = 0; double total = 0, tq = 0;
    for (int t = 0; t < threads; t++) {
        if (next < n) { const double c = trips[order ? order[next] : next]; next++; total += c; h[hn].t = c; h[hn].th = t; hn++; } else done[t] = 0.0;
    }
    for (int i = hn / 2 - 1; i >= 0; i--) sift_down(h, hn, i);
    while (hn) {
        const double now = h[0].t; const int th = h[0].th;
        if (next < n) { const double c = trips[order ? order[next] : next]; next++; total += c; h[0].t = now + c; sift_down(h, hn, 0); if (next == n) tq = now; }
        else { done[th] = now; h[0] = h[--hn]; sift_down(h, hn, 0); }
    }
    if (n <= threads) tq = 0.0;
    for (int t = 0; t < threads; t++) { const int w = t / warp; if (done[t] > wlast[w]) wlast[w] = done[t]; }
    qsort(wlast, (size_t)warps, sizeof *wlast, cmp_dbl); qsort(done, (size_t)threads, sizeof *done, cmp_dbl);
    /* real time of a tau after the queue is empty: warps that have stopped give their share to the others, up to rmax */
    #define RATE(stopped) (((double)warps / (double)(warps - (stopped))) < rmax ? ((double)warps / (double)(warps - (stopped))) : rmax)
    double time = tq, tau = tq, t95 = -1, tl5 = -1; int wi = 0; const double tau95 = done[(int)(threads * 0.05)], taul5 = done[(int)(threads * 0.95)];
    while (wi < warps && wlast[wi] <= tq) wi++;                 /* (warps that never ran) */
    for (; wi < warps; wi++) {
        const double r = RATE(wi);
        if (t95 < 0 && tau95 <= wlast[wi]) t95 = time + ((tau95 > tau ? tau95 : tau) - tau) / r;
        if (tl5 < 0 && taul5 <= wlast[wi]) tl5 = time + ((taul5 > tau ? taul5 : tau) - tau) / r;
        time += (wlast[wi] - tau) / r; tau = wlast[wi];
    }
    res_t R = { n, total, tq, time, time - (t95 < tq ? tq : t95), time - (tl5 < tq ? tq : tl5) };
    if (tau95 <= tq) R.t95 = time - tau95;                      /* 5 % of the threads had stopped before the queue was empty: cannot be, kept for safety */
    free(h); free(done); free(wlast);
    return R;
}

static int mode_sim(int argc, char **argv) {
    if (argc != 11 && argc != 14) { fprintf(stderr, "Usage: %s sim <in_soa7.bin> <results_u64.bin> <pred_u32.bin|-> <K> <asis|sort|small> <true|look|free|cls|clslook> <Q> <A> <B> [THREADS WARP RMAX]\n", argv[0]); return 1; }
    const char *inp = argv[2], *resf = argv[3], *predf = argv[4];
    const int K = atoi(argv[5]); const char *strat = argv[6], *key = argv[7];
    const double Q = atof(argv[8]), A = atof(argv[9]), B = atof(argv[10]);
    const int threads = argc == 14 ? atoi(argv[11]) : 71680, warp = argc == 14 ? atoi(argv[12]) : 32; const double rmax = argc == 14 ? atof(argv[13]) : 3.0;
    const long m = file_records(resf, 8);
    if (file_records(inp, 28) != m) { fprintf(stderr, "the input and the results differ in records\n"); return 1; }
    const int st = !strcmp(strat, "asis") ? 0 : !strcmp(strat, "sort") ? 1 : !strcmp(strat, "small") ? 2 : -1;
    const int ks = !strcmp(key, "true") ? 0 : !strcmp(key, "look") ? 1 : !strcmp(key, "free") ? 2 : !strcmp(key, "cls") ? 3 : !strcmp(key, "clslook") ? 4 : -1;
    if (st < 0 || ks < 0 || K < 1 || K > m) { fprintf(stderr, "bad strategy, key or K\n"); return 1; }
    if (st && (ks == 1 || ks == 4) && (predf[0] == '-' || file_records(predf, 4) != m)) { fprintf(stderr, "key look needs the pred file of this input\n"); return 1; }
    res_t *out = calloc((size_t)K, sizeof *out);
    static double cmean[1024], clook[1024];
    if (st && ks >= 3) {                                    /* the classes' means over the whole file */
        static double cs[1024], cl[1024], cn[1024]; const long BLK = 1 << 20;
        uint32_t *r = malloc((size_t)BLK * 28), *p = malloc((size_t)BLK * 4); uint64_t *v = malloc((size_t)BLK * 8);
        for (long base = 0; base < m; base += BLK) {
            const long n = (m - base < BLK) ? m - base : BLK;
            read_at(inp, base * 28, r, (size_t)n * 28); read_at(resf, base * 8, v, (size_t)n * 8); if (ks == 4) read_at(predf, base * 4, p, (size_t)n * 4);
            for (long i = 0; i < n; i++) { const int c = (int)(r[7 * i + 3] & 1023u); cs[c] += (double)v[i]; cn[c] += 1.0; if (ks == 4) cl[c] += (double)p[i]; }
        }
        for (int c = 0; c < 1024; c++) if (cn[c] > 0) { cmean[c] = cs[c] / cn[c]; clook[c] = cl[c] / cn[c]; }
        free(r); free(p); free(v);
    }
    #pragma omp parallel for schedule(dynamic, 1)
    for (int ch = 0; ch < K; ch++) {
        const long lo = (long)((__int128)ch * m / K), hi = (long)((__int128)(ch + 1) * m / K), n = hi - lo;
        uint64_t *res = malloc((size_t)n * 8); double *trips = malloc((size_t)n * sizeof *trips); uint32_t *order = NULL;
        read_at(resf, lo * 8, res, (size_t)n * 8);
        for (long i = 0; i < n; i++) trips[i] = A + B * (double)res[i];
        if (st) {
            kent_t *k = malloc((size_t)n * sizeof *k);
            if (ks == 0) for (long i = 0; i < n; i++) { k[i].key = trips[i]; k[i].idx = (uint32_t)i; }
            else if (ks == 1) { uint32_t *p = malloc((size_t)n * 4); read_at(predf, lo * 4, p, (size_t)n * 4); for (long i = 0; i < n; i++) { k[i].key = (double)p[i]; k[i].idx = (uint32_t)i; } free(p); }
            else {
                uint32_t *r = malloc((size_t)n * 28), *p = NULL; read_at(inp, lo * 28, r, (size_t)n * 28);
                if (ks == 4) { p = malloc((size_t)n * 4); read_at(predf, lo * 4, p, (size_t)n * 4); }
                for (long i = 0; i < n; i++) {
                    const int c = (int)(r[7 * i + 3] & 1023u); k[i].idx = (uint32_t)i;
                    k[i].key = ks == 2 ? (double)__builtin_popcount(r[7 * i + 4]) : ks == 3 ? cmean[c] : (clook[c] > 0 ? cmean[c] * (double)p[i] / clook[c] : cmean[c]);
                }
                free(r); free(p);
            }
            qsort(k, (size_t)n, sizeof *k, cmp_key_desc);
            order = malloc((size_t)n * 4);
            if (st == 1) for (long i = 0; i < n; i++) order[i] = k[i].idx;
            else {                                          /* the smallest Q percent to the end (largest of them first); the others in the file's order */
                const long ns = (long)floor((double)n * Q / 100.0), nb = n - ns; uint8_t *small = calloc((size_t)n, 1);
                for (long i = nb; i < n; i++) small[k[i].idx] = 1;
                long w = 0; for (long i = 0; i < n; i++) if (!small[i]) order[w++] = (uint32_t)i;
                for (long i = nb; i < n; i++) order[w++] = k[i].idx;
                free(small);
            }
            free(k);
        }
        out[ch] = sim_chunk(trips, order, n, threads, warp, rmax);
        free(res); free(trips); free(order);
    }
    double span = 0, ideal = 0, trips = 0;
    for (int ch = 0; ch < K; ch++) {
        printf("chunk\t%d\t%ld\t%.6e\t%.6e\t%.6e\t%.6e\t%.6e\n", ch, out[ch].records, out[ch].trips, out[ch].tq, out[ch].span, out[ch].t95, out[ch].t_last5);
        span += out[ch].span; trips += out[ch].trips; ideal += out[ch].trips / threads;
    }
    printf("total\tK=%d\tstrategy=%s\tkey=%s\tQ=%g\trecords=%ld\ttrips=%.6e\tideal=%.6e\tspan=%.6e\tidle_pct=%.4f\n", K, strat, st ? key : "-", st == 2 ? Q : 0.0, m, trips, ideal, span, 100.0 * (span - ideal) / ideal);
    return 0;
}

int main(int argc, char **argv) {
    if (argc >= 2 && !strcmp(argv[1], "pred")) return mode_pred(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "sim")) return mode_sim(argc, argv);
    fprintf(stderr, "Usage: %s pred ... | sim ...\n", argv[0]); return 1;
}
