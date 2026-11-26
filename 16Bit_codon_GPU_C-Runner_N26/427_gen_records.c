/* 427_gen_records.c -- Claude-side test-data generator (not part of the production path).
 * A C port of gen_constellations_stream_to_bin() + set_pre_queens() + build_soa_for_range() + symmetry() of
 * 426Py_kernel_maxd16_final.py, writing the 7-field CRunner record (ld rd col ctrl0 free markctrl w_lo, 28 B).
 * The order of the start constellations differs from Codon's set iteration; the multiset of records is the same.
 * No subconst cache (the .py uses none for preset_queens >= 7); preset <= 6 also runs without it here.
 *   usage: 427_gen_records <N> <preset_queens> <out.bin> [keep_every=1] [phase=0] [max_out=-1]
 * Build: gcc -O2 -o 427_gen_records 427_gen_records.c
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

static int N, PRESET;
static uint64_t BM;
static FILE *fout;
static uint64_t n_total = 0, n_out = 0, keep_every = 1, phase = 0;
static int64_t max_out = -1;

static int geti(int x) { return (x >> 15) & 31; }
static int getj(int x) { return (x >> 10) & 31; }
static int getk(int x) { return (x >> 5) & 31; }
static int getl(int x) { return x & 31; }
static int to_ijkl(int i, int j, int k, int l) { return (i << 15) + (j << 10) + (k << 5) + l; }
static int imin(int a, int b) { return a < b ? a : b; }
static int rot90(int x) { return ((N - 1 - getk(x)) << 15) + ((N - 1 - getl(x)) << 10) + (getj(x) << 5) + geti(x); }
static int mirvert(int x) { return to_ijkl(N - 1 - geti(x), N - 1 - getj(x), getl(x), getk(x)); }
static int symmetry90(int x) { return x == rot90(x); }
static uint32_t symmetry(int x) {
    if (symmetry90(x)) return 2;
    if (geti(x) == N - 1 - getj(x) && getk(x) == N - 1 - getl(x)) return 4;
    return 8;
}
static int jasmin(int x) {
    int arg = 0;
    int mv = imin(getj(x), N - 1 - getj(x));
    if (imin(geti(x), N - 1 - geti(x)) < mv) { arg = 2; mv = imin(geti(x), N - 1 - geti(x)); }
    if (imin(getk(x), N - 1 - getk(x)) < mv) { arg = 3; mv = imin(getk(x), N - 1 - getk(x)); }
    if (imin(getl(x), N - 1 - getl(x)) < mv) { arg = 1; mv = imin(getl(x), N - 1 - getl(x)); }
    for (int a = 0; a < arg; a++) x = rot90(x);
    if (getj(x) < N - 1 - getj(x)) x = mirvert(x);
    return x;
}

static unsigned char *inset;   /* 1 << 20 flags */
static int check_rotations(int i, int j, int k, int l) {
    int r1 = ((N - 1 - k) << 15) + ((N - 1 - l) << 10) + (j << 5) + i;
    int r2 = ((N - 1 - j) << 15) + ((N - 1 - i) << 10) + ((N - 1 - l) << 5) + (N - 1 - k);
    int r3 = (l << 15) + (k << 10) + ((N - 1 - i) << 5) + (N - 1 - j);
    return inset[r1] || inset[r2] || inset[r3];
}

static void put_u32(uint32_t v) { unsigned char b[4] = { (unsigned char)v, (unsigned char)(v >> 8), (unsigned char)(v >> 16), (unsigned char)(v >> 24) }; fwrite(b, 1, 4, fout); }

/* build_soa_for_range() for one constellation */
static void emit(uint64_t cld, uint64_t crd, uint64_t ccol, int start, int ijkl) {
    uint64_t idx = n_total++;
    if (idx % keep_every != phase) return;
    if (max_out >= 0 && (int64_t)n_out >= max_out) return;
    const int N1 = N - 1, N2 = N - 2;
    const uint64_t small_mask = ((uint64_t)1 << (N - 2)) - 1;
    int j = getj(ijkl), k = getk(ijkl), l = getl(ijkl);
    int jmark = 0, mark1 = 0, mark2 = 0, endmark = 0, target = 0;
    uint64_t ld = cld >> 1, rd = crd >> 1;
    uint64_t col = ((ccol >> 1) | ~small_mask) & BM;
    uint64_t LD = ((uint64_t)1 << (N1 - j)) | ((uint64_t)1 << (N1 - l));
    ld |= LD >> (N - start);
    if (start > k) rd |= (uint64_t)1 << (N1 - (start - k + 1));
    if (j >= 2 * N - 33 - start) rd |= ((uint64_t)1 << (N1 - j)) << (N2 - start);
    uint64_t freev = BM & ~(ld | rd | col);
    int j_lt_N3 = (j < N - 3), j_eq_N3 = (j == N - 3), j_eq_N2 = (j == N - 2);
    int k_lt_l = (k < l), start_lt_k = (start < k), start_lt_l = (start < l);
    int l_eq_kp1 = (l == k + 1), k_eq_lp1 = (k == l + 1);
    int j_gate = (j > 2 * N - 34 - start);
    if (j_lt_N3) {
        jmark = j + 1; endmark = N2;
        if (j_gate) {
            if (k_lt_l) {
                mark1 = k - 1; mark2 = l - 1;
                if (start_lt_l) { if (start_lt_k) target = (!l_eq_kp1) ? 0 : 4; else target = 1; }
                else target = 2;
            } else {
                mark1 = l - 1; mark2 = k - 1;
                if (start_lt_k) { if (start_lt_l) target = (!k_eq_lp1) ? 5 : 7; else target = 6; }
                else target = 2;
            }
        } else {
            if (k_lt_l) { mark1 = k - 1; mark2 = l - 1; target = (!l_eq_kp1) ? 8 : 9; }
            else { mark1 = l - 1; mark2 = k - 1; target = (!k_eq_lp1) ? 10 : 11; }
        }
    } else if (j_eq_N3) {
        endmark = N2;
        if (k_lt_l) {
            mark1 = k - 1; mark2 = l - 1;
            if (start_lt_l) { if (start_lt_k) target = (!l_eq_kp1) ? 12 : 15; else { mark2 = l - 1; target = 13; } }
            else target = 14;
        } else {
            mark1 = l - 1; mark2 = k - 1;
            if (start_lt_k) { if (start_lt_l) target = (!k_eq_lp1) ? 16 : 18; else { mark2 = k - 1; target = 17; } }
            else target = 14;
        }
    } else if (j_eq_N2) {
        if (k_lt_l) {
            endmark = N2;
            if (start_lt_l) {
                if (start_lt_k) { mark1 = k - 1; if (!l_eq_kp1) { mark2 = l - 1; target = 19; } else target = 22; }
                else { mark2 = l - 1; target = 20; }
            } else target = 21;
        } else {
            if (start_lt_k) {
                if (start_lt_l) {
                    if (k < N2) { mark1 = l - 1; endmark = N2; if (!k_eq_lp1) { mark2 = k - 1; target = 23; } else target = 24; }
                    else { if (l != N - 3) { mark2 = l - 1; endmark = N - 3; target = 20; } else { endmark = N - 4; target = 21; } }
                } else {
                    if (k != N2) { mark2 = k - 1; endmark = N2; target = 25; }
                    else { endmark = N - 3; target = 21; }
                }
            } else { endmark = N2; target = 21; }
        }
    } else {
        endmark = N2;
        if (start > k) target = 26; else { mark1 = k - 1; target = 27; }
    }
    put_u32((uint32_t)ld); put_u32((uint32_t)rd); put_u32((uint32_t)col);
    put_u32((uint32_t)target | ((uint32_t)start << 5));
    put_u32((uint32_t)freev);
    put_u32((uint32_t)(jmark & 31) | ((uint32_t)(endmark & 31) << 5) | ((uint32_t)(mark1 & 31) << 10) | ((uint32_t)(mark2 & 31) << 15));
    put_u32(symmetry(ijkl));
    n_out++;
}

static void set_pre_queens(uint64_t ld, uint64_t rd, uint64_t col, int k, int l, int row, int queens, uint64_t LD, uint64_t RD, int base) {
    if (row == k || row == l) { set_pre_queens(ld << 1, rd >> 1, col, k, l, row + 1, queens, LD, RD, base); return; }
    if (queens == PRESET) { emit(ld, rd, col, row, base); return; }
    uint64_t freev = ~(ld | rd | col | (LD >> (N - 1 - row)) | (RD << (N - 1 - row))) & BM;
    while (freev) {
        uint64_t bit = freev & (0 - freev);
        freev &= freev - 1;
        set_pre_queens((ld | bit) << 1, (rd | bit) >> 1, col | bit, k, l, row + 1, queens + 1, LD, RD, base);
    }
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s <N> <preset> <out.bin> [keep_every] [phase] [max_out]\n", argv[0]); return 1; }
    N = atoi(argv[1]); PRESET = atoi(argv[2]);
    if (argc > 4) keep_every = strtoull(argv[4], NULL, 10);
    if (argc > 5) phase = strtoull(argv[5], NULL, 10);
    if (argc > 6) max_out = atoll(argv[6]);
    if (N < 8 || N > 27 || keep_every < 1) { fprintf(stderr, "bad arguments\n"); return 1; }
    BM = ((uint64_t)1 << N) - 1;
    fout = fopen(argv[3], "wb");
    if (!fout) { perror("out"); return 1; }
    inset = (unsigned char*)calloc(1 << 20, 1);
    int *list = (int*)malloc(sizeof(int) * (1 << 20)); int nlist = 0;
    const int halfN = (N + 1) / 2, N1 = N - 1, N2 = N - 2;
    if (N % 2 == 1) {
        int center = N / 2;
        for (int l = center + 1; l < N1; l++)
            for (int i = center + 1; i < N1; i++) {
                if (i == N1 - l) continue;
                for (int j = N - center - 2; j > 0; j--) {
                    if (j == i || j == l) continue;
                    if (check_rotations(i, j, center, l)) continue;
                    int v = to_ijkl(i, j, center, l);
                    if (!inset[v]) { inset[v] = 1; list[nlist++] = v; }
                }
            }
    }
    for (int k = 1; k < halfN; k++)
        for (int l = k + 1; l < N1; l++)
            for (int i = k + 1; i < N1; i++) {
                if (i == N1 - l) continue;
                for (int j = N - k - 2; j > 0; j--) {
                    if (j == i || j == l) continue;
                    if (check_rotations(i, j, k, l)) continue;
                    int v = to_ijkl(i, j, k, l);
                    if (!inset[v]) { inset[v] = 1; list[nlist++] = v; }
                }
            }
    for (int j = 1; j < N2; j++)
        for (int l = j + 1; l < N1; l++) {
            int v = to_ijkl(0, j, 0, l);
            if (!inset[v]) { inset[v] = 1; list[nlist++] = v; }
        }
    /* jasmin + dedupe */
    unsigned char *seen = (unsigned char*)calloc(1 << 20, 1);
    int *sc = (int*)malloc(sizeof(int) * (nlist + 1)); int nsc = 0;
    for (int a = 0; a < nlist; a++) { int v = jasmin(list[a]); if (!seen[v]) { seen[v] = 1; sc[nsc++] = v; } }
    const uint64_t L = (uint64_t)1 << N1;
    for (int a = 0; a < nsc; a++) {
        int i = geti(sc[a]), j = getj(sc[a]), k = getk(sc[a]), l = getl(sc[a]);
        uint64_t Lj = L >> j, Li = L >> i, Ll = L >> l;
        uint64_t ld = ((i > 0) ? (L >> (i - 1)) : 0) | ((uint64_t)1 << (N - k));
        uint64_t rd = (L >> (i + 1)) | ((l >= 1) ? ((uint64_t)1 << (l - 1)) : 0);
        uint64_t col = 1 | L | Li | Lj;
        uint64_t LD = Lj | Ll, RD = Lj | ((uint64_t)1 << k);
        set_pre_queens(ld, rd, col, k, l, 1, (j == N1) ? 3 : 4, LD, RD, to_ijkl(i, j, k, l));
    }
    fclose(fout);
    fprintf(stderr, "[gen] N=%d preset=%d sc=%d records_total=%llu written=%llu (keep_every=%llu phase=%llu)\n",
            N, PRESET, nsc, (unsigned long long)n_total, (unsigned long long)n_out, (unsigned long long)keep_every, (unsigned long long)phase);
    return 0;
}
