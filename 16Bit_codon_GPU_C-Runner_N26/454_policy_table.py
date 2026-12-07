#!/usr/bin/env python3
# 454_policy_table.py -- reads run_*.log of 454_lane_model and prints trips, the weight of a trip (ALU weights of 447's kernel per block,
# from ncu S_z of 453 through 454_ncu_blocks.py) and their product, against the run tagged E0_base. Vote overhead: 3.0 units.
import re,glob,sys
Wt={'T':1.6,'VNQ':28.14,'LIVE':3.99,'COMMIT':10.27,'TWOCF':22.1,'POP':41.5,'RECOMP':6.2}; ALW=79.35; XF=20.0
def load(p):
    t=open(p).read(); m=re.search(r'warp_trips=(\d+) lane_trips=(\d+) active_per_warp=([\d.]+) idle_rows_lanes=([\d.]+) stall_lane_trips=(\d+)',t)
    if not m: return None
    wt=int(m.group(1)); d={'wt':wt,'lt':int(m.group(2)),'act':float(m.group(3)),'idle':float(m.group(4)),'stall':int(m.group(5))}
    d['tot']=int(re.search(r'total_sum=(\d+)',t).group(1)); d['tag']=re.search(r'tag=(\S+)',t).group(1)
    for e,a,l in re.findall(r'\[454-ev\] tag=\S+ (\S+)\s+lanes_per_trip=([\d.]+) any=([\d.]+)',t): d[e]=(float(a),float(l))
    c=re.search(r'xiter=(\d+) gate_open=(\d+)',t); d['xiter']=int(c.group(1)); d['gate']=int(c.group(2))
    d['thetaP']=int(re.search(r'thetaP=(\d+)',t).group(1)); d['theta2']=int(re.search(r'theta2=(\d+)',t).group(1))
    return d
def cost(d,over=0.0):
    wt=d['wt']; per=ALW+Wt['T']*d['T'][1]+Wt['VNQ']*max(d['V'][1],d['NQ'][1])+Wt['LIVE']*d['LIVE'][1]+Wt['COMMIT']*d['COMMIT'][1]+Wt['TWOCF']*d['TWOCF'][1]+Wt['POP']*d['POP'][1]+Wt['RECOMP']*d['RECOMP'][1]+XF*d['xiter']/wt+over
    return per,per*wt
R=[load(p) for p in sorted(glob.glob('run_E*.log')+glob.glob('run_G*.log'))]; R=[r for r in R if r]
b=[r for r in R if r['tag']=='E0_base'][0]; pb,cb=cost(b)
print(f"{'run':18s} total_ok  trips   per-trip(w)  time(no overhead)  +vote 3.0   idle_rows  twocf_any  pop_any  gate_open  xiter/trip")
for r in R:
    over=3.0 if (r['thetaP']>0 or r['theta2']>1) else 0.0
    p0,c0=cost(r); p1,c1=cost(r,over)
    print(f"{r['tag']:18s} {str(r['tot']==b['tot']):7s} {r['wt']/b['wt']:6.4f}  {p0:7.2f} ({p0/pb:6.4f})   {c0/cb:6.4f}          {c1/cb:6.4f}    {r['idle']:5.2f}     {r['TWOCF'][1]:5.3f}    {r['POP'][1]:5.3f}   {r['gate']/r['wt']:5.3f}     {r['xiter']/r['wt']:5.3f}")
