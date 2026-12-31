# Noise only: residuals with rows or years exchanged and signs. The outcomes are never set against the dose in their own order.
import sys, numpy as np
sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[2]/"src")); from City_Margins import wage as W
P,N=sys.argv[1:3]; d=W.Data(P,N); Y,B,g=d.changes(W.YEARS),d.bites(W.YEARS),d.rises(W.YEARS); unit=W.spread(B)*g.mean()
D=W.Dealt(B,g,(),999)
for k,ax in (("years",-2),("cities",-1)):
    s=lambda V:(np.abs((V*D.dose).sum((-1,-2)))/np.sqrt(((V*D.dose).sum(ax)**2).sum(-1)))
    print(k,"groups; statistic of an endless effect",round(float(s(D.dose)),2),"share of draws as large",float((s(D.V[k])>=s(D.dose)-1e-12).mean()))
w=(D.dose**2).sum(0); print("weight of each year",dict(zip(W.YEARS,(w/w.sum()).round(2))))
rng=np.random.default_rng(5); dd=(D.dose**2).sum()
for o in range(3):
    e=W.level(Y[...,o]); n,m=e.shape
    for tag in("cities","years"):
        hit={"years":0,"cities":0,"wider":0}; wid=[]
        for _ in range(1000):
            s=e[rng.permutation(n)]*rng.choice([-1,1],(n,1)) if tag=="cities" else e[:,rng.permutation(m)]*rng.choice([-1,1],(1,m))
            res={}
            for k in("years","cities"):
                a=(D.V[k]*s).sum((-1,-2)); c=(D.V[k]*D.dose).sum((-1,-2)); A=(D.dose*s).sum()
                t=np.linspace(-3,3,241)/unit; p=(1+(np.abs(a[:,None]-c[:,None]*t)>=np.abs(A-dd*t)-1e-12).sum(0))/1000
                ok=np.flatnonzero(p>.05); res[k]=(t[ok[0]]*unit,t[ok[-1]]*unit); hit[k]+=res[k][0]<=0<=res[k][1]
            z=max(res.values(),key=lambda x:x[1]-x[0]); hit["wider"]+=z[0]<=0<=z[1]; wid.append((z[1]-z[0])/2)
        print(W.OUTCOMES[o],tag,"exchanged; coverage without the denominator",{k:v/1000 for k,v in hit.items()},"half width",round(float(np.median(wid)),2))
