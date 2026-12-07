#!/usr/bin/env python3
# 454_ncu_blocks.py <S_z_source.csv> -- groups the SASS instructions of kernel_qmrv_gpu by the lanes that execute them (ncu SourceCounters),
# and prints per warp trip: instructions, ALU weight (the ruler of 444 / 445), share, lanes.
import csv,sys,collections,re
rows=list(csv.reader(open(sys.argv[1],encoding='utf-8',errors='replace')))
h=[i for i,r in enumerate(rows) if r and r[0]=='Address'][0]; H=rows[h]
ie=H.index('Instructions Executed'); it=H.index('Thread Instructions Executed')
W={'IADD3':1.0,'IMAD.IADD':0.6,'IMAD':0.6,'IMAD.MOV':0.25,'SHF':1.0,'LOP3':1.0,'FLO':1.0,'POPC':1.0,'SEL':1.0,'ISETP':0.1,'BRA':0.1}
def cls(s):
    s=re.sub(r'^@!?P\d\s+','',s.strip()); op=s.split()[0]
    for k in ('IMAD.MOV','IMAD.IADD','IMAD','SHF','LOP3','LDL','FLO','STL','ISETP','IADD3','POPC','SEL','BRA'):
        if op.startswith(k): return k
    return op.split('.')[0]
I=[(r[1],int(r[ie] or 0),int(r[it] or 0)) for r in rows[h+1:] if len(r)>it and r[0].startswith('0x')]
TE=sum(e for _,e,_ in I); trips=sorted(e for _,e,_ in I)[-60]   # the always-executed group
import statistics
alw=[e for _,e,_ in I if e>0]; trips=statistics.mode([e for _,e,_ in I if e>5e9 and e<7e9])
print('warp trips',trips,'inst/trip',round(TE/trips,1))
names={27.7:'R+always',26.8:'T entry',23.1:'verdict+next queen',17.1:'live',16.2:'commit',1.6:'two rows (closed form)',9.9:'pop (2 frames)',6.1:'pop: recompute'}
g=collections.OrderedDict()
for s,e,t in I:
    if e==0: continue
    c=cls(s); lanes=round(t/e,1)
    k=names.get(lanes,'BSYNC etc.' if c in('BSYNC','BSSY') or e>trips*1.2 else 'other')
    d=g.setdefault(k,[0,0.0,0.0,0.0,collections.Counter()]); d[0]+=1; d[1]+=e/trips; d[2]+=W.get(c,0.0)*e/trips; d[3]+=t/trips; d[4][c]+=1
TW=sum(d[2] for d in g.values())
print(f"{'block':28s} static  inst/trip  ALU-weight/trip  share  lanes")
for k,d in sorted(g.items(),key=lambda kv:-kv[1][2]):
    print(f"{k:28s} {d[0]:5d} {d[1]:9.2f} {d[2]:10.2f} {100*d[2]/TW:9.1f}% {d[3]/d[1] if d[1] else 0:6.1f}  {dict(d[4].most_common(7))}")
print('total weighted/trip',round(TW,1),'raw/trip',round(sum(d[1] for d in g.values()),1))
