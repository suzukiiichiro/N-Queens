#!/usr/bin/env python3
# 454_gen_tree_model.py -- builds 454_tree_model.c from a qmrv kernel source (default: 453_kernel_maxd16.cu).
#   It takes the DEFAULT build's process_queue_mrv after preprocessing (gcc -E -P), turns the body of its for(;;) into
#   "one call = one trip of one lane", and marks the blocks a lane goes through (verdict, commit, two-row closed form,
#   pop, second frame, recompute, next queen). 454_tree_driver.inc runs W warps of 32 such lanes on a shared queue.
#   Nothing of the search is rewritten by hand: the text is the kernel's own. CPU only.
#   On top of 454_lane_model: the tree-side rules, chosen at run time by the last argument (var):
#     0 the kernel as it is;  1 a column offered by exactly ONE row is given to that row (no sibling), when the best row has two candidates
#     or more -- the column counts come from the row evaluations (twice |= once & c);  2 = 1 and dead when a second such column has the same row;
#     3 = 1 with exact column counts;  4 only when the best row itself is that one row.
# Use:  python3 454_gen_tree_model.py [453_kernel_maxd16.cu]  &&  gcc -O2 -x c -o 454_tree_model 454_tree_model.c -lm
#       ./454_tree_model 21 <sched input> <every> <threads> 1 1000000 0 <tag> 0 <var>
import re,sys,subprocess
CU=sys.argv[1] if len(sys.argv)>1 else '453_kernel_maxd16.cu'
pp=subprocess.run(['gcc','-E','-P','-x','c',CU],capture_output=True,text=True).stdout.split('\n')
a=[i for i,l in enumerate(pp) if l.startswith('static uint64_t process_queue_mrv(')][0]
b=[i for i,l in enumerate(pp) if i>a and l.startswith('}')][0]
src=pp[a:b+1]
i0=[i for i,l in enumerate(src) if l.strip()=='for (;;) {'][0]
i1=[i for i,l in enumerate(src) if l.strip()=='return thread_total;'][0]-1   # the closing brace of for
body=src[i0+1:i1]
def patch(pred,add,count=1,where='after'):
    n=0
    for i,l in enumerate(body):
        if pred(l):
            body[i]= l+' '+add if where=='after' else add+' '+l
            n+=1
            if n==count: break
    assert n==count,(add,n)
S=lambda s:(lambda l:l.strip()==s)
patch(S('if (a == 0u) {'),'ev |= E_T;')
patch(S('if (mode != 0u) {'),'ev |= E_V;')
patch(S('if (live != 0u) {'),'ev |= E_LIVE;')
patch(S('if (na == 2u) {'),'if (na == 2u && !allow2) { mode = 1u; ev |= E_STALL; goto rows_; }',where='before')
patch(lambda l:('rows_' in l and l.strip().endswith('if (na == 2u) {')),'ev |= E_TWOCF;')
patch(S('if (has_q != 0u) {'),'ev |= E_PUSH;')
patch(S('dA = cA;'),'ev |= E_COMMIT;')
patch(S('if (p_av == 0u) {'),'ev |= E_P0;')
patch(S('if (sp == 0) {'),'ev |= E_FETCH; if (dry) goto save_;')
patch(S('sp -= 1;'),'ev |= E_POP; npop++; { int k_ = 0, s_ = sp; while (s_ > 0) { k_++; s_--; if ((stk[s_] & 0x400u) == 0u) break; } *runk = (uint32_t)k_; }',where='before')
for i,l in enumerate(body):
    if l.strip().startswith('do { sp -= 1; f = (uint32_t)stk[sp];'):
        one=l.strip()[len('do { '):l.strip().rindex('} while (0);')]
        body[i]='{ ev |= E_POP2; npop++; '+one+' } for (int x_ = 0; x_ < extra && (f & 0x400u) != 0u && sp != 0; x_++) { npop++; nx++; ev |= E_POPX; '+one+' } if ((f & 0x400u) != 0u && sp != 0) ev |= E_NEED3;'
    if l.strip()=='if ((f & 0x400u) != 0u && sp != 0) {': body[i]=l+' ev |= E_NEED2;'
patch(S('if ((f & 0x400u) == 0u) {'),'ev |= E_RECOMP;')
patch(S('if (p_av != 0u) {'),'ev |= E_NQ;')
patch(S('if ((key < 32u)) {'),'ev |= E_DEADROW;')
patch(S('break;'),'L->done = 1; goto save_;',where='before')
ir=[i for i,l in enumerate(body) if l.strip().startswith('do { const uint32_t jj_')][0]
body.insert(ir,'rows_: if (mode == 1u && a != 0u) { rn = (uint32_t)__builtin_popcount(a); if (rn > 8u) rn = 8u; }')

# --- tree-side variants ---
for i,l in enumerate(body):
    if 'once |= c_;' in l:
        body[i]=l.replace('once |= c_;','twice |= once & c_; once |= c_;')
n=0
for i,l in enumerate(body):
    if l.strip()=='live = 1u;' and n==0:
        n=1
        body[i]=l+r""" if (g_var >= 1 && na > 2u) { const uint32_t cnt_ = (uint32_t)__builtin_popcount(av); uint32_t sing_ = once & ~twice & cf; if (g_var == 3) { uint32_t o_ = 0u, t_ = 0u; for (uint32_t s_ = 1u; s_ < 19u; s_++) if ((ca >> s_) & 1u) { const uint32_t c2_ = qmrv_cand_pos(rw[s_], cA, cB, cf); t_ |= o_ & c2_; o_ |= c2_; } sing_ = o_ & ~t_; } st_live++; if (cnt_ >= 2u && g_var == 4) { st_branch++; if ((av & sing_) != 0u) { st_sing++; const uint32_t h_ = av & sing_; av = h_ & (0u - h_); } } else if (cnt_ >= 2u) { st_branch++; if (sing_ != 0u) { st_sing++;
            const uint32_t b1_ = sing_ & (0u - sing_); uint32_t rr_ = 0u, nr_ = 0u; for (uint32_t s_ = 1u; s_ < 19u; s_++) if ((ca >> s_) & 1u) { if (qmrv_cand_pos(rw[s_], cA, cB, cf) & b1_) { rr_ = s_; nr_++; } }
            if (nr_ != 1u) { fprintf(stderr, "[455-FSC] providers=%u\n", nr_); abort(); }
            if (g_var == 2) { const uint32_t rest_ = sing_ ^ b1_; if (rest_ != 0u) { const uint32_t b2_ = rest_ & (0u - rest_); if (qmrv_cand_pos(rw[rr_], cA, cB, cf) & b2_) { st_conf++; live = 0u; } } }
            row = rr_; rp_ = rw[row]; av = b1_; } } }"""
assert n==1
sc=['cv','ct','w_lo','fcol','alive','a','msk','once','twice','nz','key','na','mode','p_row','p_pos','p_av','q_bi','has_q','cf','ca','sl']
u64=['thread_total','total','dA','dB','cA','cB']
out=[]
out.append('#define main cu_main_unused\n#include "'+CU+'"\n#undef main\n')
out.append('static int g_var = 0; static uint64_t st_live = 0, st_branch = 0, st_sing = 0, st_conf = 0;')
out.append('enum { E_T=1,E_V=2,E_LIVE=4,E_TWOCF=8,E_COMMIT=16,E_PUSH=32,E_P0=64,E_FETCH=128,E_POP=256,E_POP2=512,E_RECOMP=1024,E_NQ=2048,E_DEADROW=4096,E_STALL=8192,E_NEED2=16384,E_POPX=32768,E_NEED3=65536 };')
out.append('typedef struct { uint32_t '+','.join(sc)+'; uint64_t '+','.join(u64)+'; int64_t idx; int sp; int done; uint64_t ck[6]; uint32_t rwt[19]; uint16_t stk[18]; uint8_t rw[19]; } Lane;')
out.append('static void lane_init(Lane *L) { memset(L, 0, sizeof *L); L->idx = -1; L->key = 0xFFFFFFE0u; L->sl = 1u; L->rw[0] = 0u; }')
out.append('static uint32_t lane_trip(Lane *L, int allow2, int extra, int dry, uint32_t *nxp, uint32_t *rows_needed, uint32_t *frames, uint32_t *runk,\n  const uint32_t* ld_arr, const uint32_t* rd_arr, const uint32_t* col_arr, const uint32_t* ctrl0_arr, const uint32_t* free_arr, const uint32_t* markctrl_arr, const uint32_t* w_lo_arr, const uint8_t* meta_next, uint64_t* rec_results, uint32_t* next_idx, int64_t m, uint32_t bm, uint32_t n4) {')
out.append('  uint32_t ev = 0, rn = 0, npop = 0, nx = 0;')
out.append('  uint32_t '+', '.join(f'{v} = L->{v}' for v in sc)+';')
out.append('  uint64_t '+', '.join(f'{v} = L->{v}' for v in u64)+';')
out.append('  int64_t idx = L->idx; int sp = L->sp; uint64_t * const ck = L->ck; uint32_t * const rwt = L->rwt; uint16_t * const stk = L->stk; uint8_t * const rw = L->rw;')
out.append('  for (;;) {')
out+=body
out.append('  break; }')
out.append('  save_:')
out.append('  '+' '.join(f'L->{v} = {v};' for v in sc+u64)+' L->idx = idx; L->sp = sp; *rows_needed = rn; *frames = npop; *nxp = nx; return ev;')
out.append('}')
out.append('#include "454_tree_driver.inc"')
open('454_tree_model.c','w').write('\n'.join(out)+'\n')
print('body lines',len(body))
