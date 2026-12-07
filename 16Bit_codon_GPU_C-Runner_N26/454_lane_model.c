#define main cu_main_unused
#include "453_kernel_maxd16.cu"
#undef main

enum { E_T=1,E_V=2,E_LIVE=4,E_TWOCF=8,E_COMMIT=16,E_PUSH=32,E_P0=64,E_FETCH=128,E_POP=256,E_POP2=512,E_RECOMP=1024,E_NQ=2048,E_DEADROW=4096,E_STALL=8192,E_NEED2=16384,E_POPX=32768,E_NEED3=65536 };
typedef struct { uint32_t cv,ct,w_lo,fcol,alive,a,msk,once,twice,nz,key,na,mode,p_row,p_pos,p_av,q_bi,has_q,cf,ca,sl; uint64_t thread_total,total,dA,dB,cA,cB; int64_t idx; int sp; int done; uint64_t ck[6]; uint32_t rwt[19]; uint16_t stk[18]; uint8_t rw[19]; } Lane;
static void lane_init(Lane *L) { memset(L, 0, sizeof *L); L->idx = -1; L->key = 0xFFFFFFE0u; L->sl = 1u; L->rw[0] = 0u; }
static uint32_t lane_trip(Lane *L, int allow2, int extra, int dry, uint32_t *nxp, uint32_t *rows_needed, uint32_t *frames, uint32_t *runk,
  const uint32_t* ld_arr, const uint32_t* rd_arr, const uint32_t* col_arr, const uint32_t* ctrl0_arr, const uint32_t* free_arr, const uint32_t* markctrl_arr, const uint32_t* w_lo_arr, const uint8_t* meta_next, uint64_t* rec_results, uint32_t* next_idx, int64_t m, uint32_t bm, uint32_t n4) {
  uint32_t ev = 0, rn = 0, npop = 0, nx = 0;
  uint32_t cv = L->cv, ct = L->ct, w_lo = L->w_lo, fcol = L->fcol, alive = L->alive, a = L->a, msk = L->msk, once = L->once, twice = L->twice, nz = L->nz, key = L->key, na = L->na, mode = L->mode, p_row = L->p_row, p_pos = L->p_pos, p_av = L->p_av, q_bi = L->q_bi, has_q = L->has_q, cf = L->cf, ca = L->ca, sl = L->sl;
  uint64_t thread_total = L->thread_total, total = L->total, dA = L->dA, dB = L->dB, cA = L->cA, cB = L->cB;
  int64_t idx = L->idx; int sp = L->sp; uint64_t * const ck = L->ck; uint32_t * const rwt = L->rwt; uint16_t * const stk = L->stk; uint8_t * const rw = L->rw;
  for (;;) {
        ((void)0);
        if (a == 0u) { ev |= E_T;
            ((void)0);
            if (mode != 0u) { ev |= E_V;
                uint32_t live = 0u, row = 0u, av = 0u;
                uint32_t rp_ = 0u;
                if (mode == 1u) {
                    mode = 0u;
                    if ((key >= 32u) && ((((cf) & ~(once)) & ~1u) == 0u) && (1)) {
                        row = key & 31u;
                        {
                            rp_ = rw[row];
                            av = qmrv_cand_pos(rp_, cA, cB, cf);
                            live = 1u;
                        }
                    }
                } else {
                    mode = 0u;
                    row = key & 31u;
                    av = mrv_cand(rw[row], dA, dB, msk);
                    rp_ = rw[row];
                    live = ((key >> 5) == 0u) ? 1u : 0u;
                }
                if (mode == 0u) {
                    if (live != 0u) { ev |= E_LIVE;
                        const uint32_t r_pos = rp_;
                        if (na < 2u || row == 0u || av == 0u) {
                            fprintf(stderr, "[QMRV-STATE] idx=%lld na=%u row=%u av=%u key=0x%x\n", (long long)idx, na, row, av, key);
                            fflush(stderr);
                            abort();
                        }
if (na == 2u && !allow2) { mode = 1u; ev |= E_STALL; goto rows_; }                         if (na == 2u) { ev |= E_TWOCF;
                            const uint32_t wo = rw[mrv_bfind(ca ^ (1u << row))];
                            {
                                const uint32_t ob = qmrv_cand_pos(wo, cA, cB, cf);
                                const uint32_t o_pos = wo;
                                const uint32_t dd = (o_pos > r_pos) ? (o_pos - r_pos) : (r_pos - o_pos);
                                total += (uint32_t)__builtin_popcount(av) * (uint32_t)__builtin_popcount(ob)
                                       - (uint32_t)__builtin_popcount(av & ob)
                                       - (uint32_t)__builtin_popcount((av << dd) & ob)
                                       - (uint32_t)__builtin_popcount((av >> dd) & ob);
                            }
                            live = 0u;
                            ((void)0);
                        } else {
                            if (has_q != 0u) { ev |= E_PUSH;
                                if (sp >= 18) {
                                    fprintf(stderr, "[QMRV-STACK-OVERFLOW] idx=%lld sp=%d\n", (long long)idx, sp);
                                    fflush(stderr);
                                    abort();
                                }
                                stk[sp] = (uint16_t)(p_row | (q_bi << 5) | ((p_av == 0u) ? 0x400u : 0u) | (p_pos << 11));
                                sp += 1;
                                ((void)0);
                                ((void)0);
                            }
                            dA = cA; ev |= E_COMMIT;
                            dB = cB;
                            fcol = cf;
                            alive = ca;
                            p_row = row;
                            p_pos = r_pos;
                            p_av = av;
                            ((void)0);
                        }
                    }
                    if (live == 0u) {
                        if (has_q == 0u) {
                            p_av = 0u;
                        }
                    }
                }
            }
            if (mode == 0u) {
                if (p_av == 0u) { ev |= E_P0;
                    if (sp == 0) { ev |= E_FETCH; if (dry) goto save_;
                        if (idx >= 0) {
                            rec_results[idx] = total * (uint64_t)w_lo;
                            thread_total += 1u;
                        }
                        total = 0;
                        idx = (int64_t)__atomic_fetch_add((next_idx), 1u, 0);
                        if (idx >= m) {
L->done = 1; goto save_;                             break;
                        }
                        ((void)0);
                        const uint32_t root_a = free_arr[idx] & bm;
                        w_lo = w_lo_arr[idx];
                        has_q = 0u;
                        if (root_a != 0u) {
                            uint32_t nrows = 0u, imm = 0u;
                            const uint32_t rc = qmrv_rows(ld_arr[idx], rd_arr[idx], col_arr[idx], root_a,
                                                          ctrl0_arr[idx], markctrl_arr[idx], meta_next, bm, n4,
                                                          rwt, &nrows, &imm);
                            cv = 0u;
                            if (rc == 2u) {
                                fprintf(stderr, "[MRV-ROWS-OVERFLOW] qmrv idx=%lld rows=%u (MRV_MAXROWS=%d, pos <= 31)\n", (long long)idx, nrows, 18);
                                fflush(stderr);
                                abort();
                            }
                            if (rc == 1u) {
                                uint32_t cover = 0u;
                                for (uint32_t s = 0u; s < nrows; s++) cover |= rwt[qmrv_slot(s)] & 0x07FFFFFFu;
                                if ((uint32_t)__builtin_popcount(cover) > nrows || nrows < 2u) {
                                    fprintf(stderr, "[MRV-COVER-EXCEEDS-ROWS] qmrv idx=%lld rows=%u static_cover=0x%x\n", (long long)idx, nrows, cover);
                                    fflush(stderr);
                                    abort();
                                }
                            }
                            if (rc == 1u) {
                                dA = 0;
                                dB = 0;
                                fcol = bm & ~col_arr[idx];
                                alive = 0u;
                                for (uint32_t dd = 0u; dd < nrows; dd++) alive |= 1u << qmrv_slot((int)dd);
                                {
                                    uint64_t fA = 0, fB = 0;
                                    uint32_t w0[(18 + 1)];
                                    for (int s = 0; s < (18 + 1); s++) w0[s] = rwt[s];
                                    for (uint32_t dd = 0u; dd < nrows; dd++) {
                                        const uint32_t s_ = (uint32_t)qmrv_slot((int)dd);
                                        const uint32_t w_ = rwt[s_];
                                        const uint32_t q_ = w_ >> 27;
                                        const uint32_t c_ = w_ & fcol;
                                        fA |= (uint64_t)c_ << q_;
                                        fB |= (uint64_t)c_ << (32u - q_);
                                        rw[s_] = (uint8_t)q_;
                                    }
                                    dA = ~fA;
                                    dB = ~fB;
                                    for (uint32_t dd = 0u; dd < nrows; dd++) {
                                        const uint32_t s_ = (uint32_t)qmrv_slot((int)dd);
                                        if (qmrv_cand_pos(rw[s_], dA, dB, fcol) != (w0[s_] & 0x07FFFFFFu)) {
                                            fprintf(stderr, "[QMRV-POSB] idx=%lld slot=%u: the row's candidates 0x%x are not what the masks give (0x%x)\n",
                                                    (long long)idx, s_, w0[s_] & 0x07FFFFFFu, qmrv_cand_pos(rw[s_], dA, dB, fcol));
                                            fflush(stderr);
                                            abort();
                                        }
                                    }
                                }
                                a = alive;
                                msk = fcol;
                                cA = dA;
                                cB = dB;
                                cf = fcol;
                                ca = alive;
                                sl = a & (0u - a);
                                once = 0u;
                                twice = 0u;
                                nz = 0u;
                                key = 0xFFFFFFE0u;
                               
                                na = nrows;
                                mode = 1u;
                                ((void)0);
                            } else {
                                total = (uint64_t)imm;
                            }
                        }
                    } else {
                        uint32_t f, fi;
                        ((void)0);
                        if (cv != 0u && 2 != 2 && 2 != 3) {
                            const uint64_t c2 = ck[(3u * ct + 2u)];
                            dA = ck[(3u * ct)];
                            dB = ck[(3u * ct + 1u)];
                            fcol = (uint32_t)c2 & 0x07FFFFFFu;
                            p_row = ((uint32_t)c2 >> 27) & 31u;
                            alive = (uint32_t)(c2 >> 32) & 0x0007FFFFu;
                            fi = (uint32_t)(c2 >> 51) & 31u;
                            sp = (int)((uint32_t)(c2 >> 56) & 31u);
                            p_pos = rw[p_row];
                            p_av = qmrv_cand_pos(p_pos, dA, dB, fcol) & (0xFFFFFFFEu << fi);
                            ct ^= 1u;
                            cv -= 1u;
                            f = 0u;
                            ((void)0);
                        } else {
ev |= E_POP; npop++; { int k_ = 0, s_ = sp; while (s_ > 0) { k_++; s_--; if ((stk[s_] & 0x400u) == 0u) break; } *runk = (uint32_t)k_; }                             sp -= 1;
                            f = (uint32_t)stk[sp];
                            fi = (f >> 5) & 31u;
                            p_row = f & 31u;
                            p_pos = f >> 11;
                            { const uint32_t fb_ = 1u << fi; dA ^= ((uint64_t)(fb_) << (p_pos)); dB ^= (((uint64_t)(fb_) << 32) >> (p_pos)); fcol ^= fb_; }
                            alive ^= 1u << p_row;
                            ((void)0);
                        if ((f & 0x400u) != 0u && sp != 0) { ev |= E_NEED2;
{ ev |= E_POP2; npop++; sp -= 1; f = (uint32_t)stk[sp]; fi = (f >> 5) & 31u; p_row = f & 31u; p_pos = f >> 11; { const uint32_t fb_ = 1u << fi; dA ^= ((uint64_t)(fb_) << (p_pos)); dB ^= (((uint64_t)(fb_) << 32) >> (p_pos)); fcol ^= fb_; } alive ^= 1u << p_row; ((void)0);  } for (int x_ = 0; x_ < extra && (f & 0x400u) != 0u && sp != 0; x_++) { npop++; nx++; ev |= E_POPX; sp -= 1; f = (uint32_t)stk[sp]; fi = (f >> 5) & 31u; p_row = f & 31u; p_pos = f >> 11; { const uint32_t fb_ = 1u << fi; dA ^= ((uint64_t)(fb_) << (p_pos)); dB ^= (((uint64_t)(fb_) << 32) >> (p_pos)); fcol ^= fb_; } alive ^= 1u << p_row; ((void)0);  } if ((f & 0x400u) != 0u && sp != 0) ev |= E_NEED3;
                        }
                        if ((f & 0x400u) == 0u) { ev |= E_RECOMP;
                            p_av = qmrv_cand_pos(rw[p_row], dA, dB, fcol) & (0xFFFFFFFEu << fi);
                        }
                        }
                    }
                }
                if (p_av != 0u) { ev |= E_NQ;
                    const uint32_t bit = p_av & (0u - p_av);
                    p_av ^= bit;
                    q_bi = mrv_bfind(bit);
                    cA = dA ^ ((uint64_t)(bit) << (p_pos));
                    cB = dB ^ (((uint64_t)(bit) << 32) >> (p_pos));
                    cf = fcol ^ bit;
                    ca = alive ^ (1u << p_row);
                    has_q = 1u;
                    a = ca;
                    msk = cf;
                    sl = a & (0u - a);
                    once = 0u;
                    twice = 0u;
                    nz = 0u;
                    key = 0xFFFFFFE0u;
                   
                    na = (uint32_t)__builtin_popcount(ca);
                    mode = 1u;
                    ((void)0);
                    ((void)0);
                }
            }
        }
rows_: if (mode == 1u && a != 0u) { rn = (uint32_t)__builtin_popcount(a); if (rn > 8u) rn = 8u; }
        do { const uint32_t jj_ = mrv_bfind(a | sl); a &= ~(1u << jj_); const uint32_t c_ = qmrv_cand_pos((rw[jj_]), cA, cB, msk); once |= c_; const uint32_t kk_ = ((uint32_t)__builtin_popcount(c_) << 5) + jj_; if (kk_ < key) { key = kk_; } } while (0);
        do { const uint32_t jj_ = mrv_bfind(a | sl); a &= ~(1u << jj_); const uint32_t c_ = qmrv_cand_pos((rw[jj_]), cA, cB, msk); once |= c_; const uint32_t kk_ = ((uint32_t)__builtin_popcount(c_) << 5) + jj_; if (kk_ < key) { key = kk_; } } while (0);
        do { const uint32_t jj_ = mrv_bfind(a | sl); a &= ~(1u << jj_); const uint32_t c_ = qmrv_cand_pos((rw[jj_]), cA, cB, msk); once |= c_; const uint32_t kk_ = ((uint32_t)__builtin_popcount(c_) << 5) + jj_; if (kk_ < key) { key = kk_; } } while (0);
        do { const uint32_t jj_ = mrv_bfind(a | sl); a &= ~(1u << jj_); const uint32_t c_ = qmrv_cand_pos((rw[jj_]), cA, cB, msk); once |= c_; const uint32_t kk_ = ((uint32_t)__builtin_popcount(c_) << 5) + jj_; if (kk_ < key) { key = kk_; } } while (0);
        do { const uint32_t jj_ = mrv_bfind(a | sl); a &= ~(1u << jj_); const uint32_t c_ = qmrv_cand_pos((rw[jj_]), cA, cB, msk); once |= c_; const uint32_t kk_ = ((uint32_t)__builtin_popcount(c_) << 5) + jj_; if (kk_ < key) { key = kk_; } } while (0);
        do { const uint32_t jj_ = mrv_bfind(a | sl); a &= ~(1u << jj_); const uint32_t c_ = qmrv_cand_pos((rw[jj_]), cA, cB, msk); once |= c_; const uint32_t kk_ = ((uint32_t)__builtin_popcount(c_) << 5) + jj_; if (kk_ < key) { key = kk_; } } while (0);
        do { const uint32_t jj_ = mrv_bfind(a | sl); a &= ~(1u << jj_); const uint32_t c_ = qmrv_cand_pos((rw[jj_]), cA, cB, msk); once |= c_; const uint32_t kk_ = ((uint32_t)__builtin_popcount(c_) << 5) + jj_; if (kk_ < key) { key = kk_; } } while (0);
        do { const uint32_t jj_ = mrv_bfind(a | sl); a &= ~(1u << jj_); const uint32_t c_ = qmrv_cand_pos((rw[jj_]), cA, cB, msk); once |= c_; const uint32_t kk_ = ((uint32_t)__builtin_popcount(c_) << 5) + jj_; if (kk_ < key) { key = kk_; } } while (0);
        if (mode == 1u) {
            if ((key < 32u)) { ev |= E_DEADROW;
                a = 0u;
                ((void)0);
            }
        }
  break; }
  save_:
  L->cv = cv; L->ct = ct; L->w_lo = w_lo; L->fcol = fcol; L->alive = alive; L->a = a; L->msk = msk; L->once = once; L->twice = twice; L->nz = nz; L->key = key; L->na = na; L->mode = mode; L->p_row = p_row; L->p_pos = p_pos; L->p_av = p_av; L->q_bi = q_bi; L->has_q = has_q; L->cf = cf; L->ca = ca; L->sl = sl; L->thread_total = thread_total; L->total = total; L->dA = dA; L->dB = dB; L->cA = cA; L->cB = cB; L->idx = idx; L->sp = sp; *rows_needed = rn; *frames = npop; *nxp = nx; return ev;
}
#include "454_lane_driver.inc"
