"""Diagnostic, not a planned test: response of PTAH to slower growth with and without 2020-2021 in its training."""
import sys,time,json,numpy as np
sys.path.insert(0,'src')
import torch; torch.set_num_threads(1)
from joblib import Parallel,delayed
from City_Margins_Benchmark import readings as B
from City_Margins import forecaster as F
from so3_baselines.panel import PANDEMIC,HORIZONS
def load():
    for k in ('load','read','load_panel','read_panel'):
        import so3_baselines.panel as p
        if hasattr(p,k): return getattr(p,k)('datasets/so3-city-panel/panel-2007-2026.csv')
def job(panel,last,rate,member,drop):
    torch.set_num_threads(1)
    if drop and not hasattr(F,'_t'):
        F._t=F.targets
    if hasattr(F,'_t'):
        t0=F._t
        def tg(panel,past,rate,until,left_out=()):
            y=t0(panel,past,rate,until,left_out).copy(); n=len(panel.cities)
            q=panel.quarters[0]+past; ends=q[:,None]+np.array(HORIZONS)
            bad=np.isin(ends,PANDEMIC)|np.isin(q,PANDEMIC)[:,None]
            y[np.repeat(bad,n,0)]=np.nan; return y
        F.targets=tg if drop else t0
    return B.fit_one(panel,last,rate,member,1)
panel=load(); yr=B.years(panel); t=time.time()
plan22=B.fit_plan(panel,2023); plan16=[x for x in B.fit_plan(panel,2016) if yr[x[1][-1]]<=2019 or yr[x[0]]<=2018]
jobs=[('no pandemic',s,r,m,True) for s,_ in plan22 for m in B.MEMBERS[::-1] for r in (F.U,F.P)]+[('before 2020',s,r,m,False) for s,_ in plan16 for m in B.MEMBERS[::-1] for r in (F.U,F.P)]
jobs.sort(key=lambda j:j[3]!='attention')
print(len(jobs),'fits',[panel.label(s) for s,_ in plan16],flush=True)
got=Parallel(int(sys.argv[1]))(delayed(job)(panel,s,r,m,d) for _,s,r,m,d in jobs)
M={}
for (v,s,r,m,_),g in zip(jobs,got): M.setdefault(v,{}).setdefault(s,{}).setdefault(r,{})[m]=g
out={}
for v,plan,ok in (('no pandemic',plan22,lambda y:y>=2023),('before 2020',plan16,lambda y:2016<=y<=2019)):
    R=[];O=[]
    for s,o in plan:
        o=[k for k in o if ok(yr[k])]
        if o: R.append(B.slowdown(panel,M[v][s],o)); O+=o
    out[v]=[x for x in B.response_summary(panel,np.concatenate(R,3),O) if x['points lowered'] in (2.,-2.) and x['horizon'] in (1,4)]
    # forecasts for the error
    E=np.concatenate([F.rates(F.cases(panel,o),*((M[v][s][k]['trees'](F.cases(panel,o))+M[v][s][k]['attention'](F.cases(panel,o)))/2 for k in (F.U,F.P))).reshape(3,len(o),-1,F.H) for s,o in plan],1)
    OO=[k for _,o in plan for k in o]; np.savez(f"{sys.argv[2]}/diag-{v.replace(' ','-')}.npz",forecast=E,origins=OO)
json.dump(out,open(sys.argv[2]+'/diag.json','w'))
print('seconds',round(time.time()-t))
for v,L in out.items():
    print('==',v)
    for x in L:
        if x['points lowered']==2.: print(x['variant'],x['member'],'h',x['horizon'],x['margin'],'%.2f [%.2f, %.2f]'%(x['response'],*x['interval']))
