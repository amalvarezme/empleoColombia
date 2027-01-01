"""Rank tests between forecasters from stored errors: Friedman over all methods, Wilcoxon signed-rank of FORCE-Col against each one, Holm over them; by city (23) and by year (12).

Added after the results were known, as in the study of PTAH; no model is fitted again except the classical references, which are deterministic. Cities share shocks, so the unit declared
for the hypotheses stays the year. Run: PYTHONPATH=src python scripts/analysis/so3_rank_tests.py"""
import json, warnings
from pathlib import Path
import numpy as np
from City_Margins import scores as S
from City_Margins_Benchmark import inference as T
from City_Margins_Benchmark import score as B
from City_Margins_Benchmark.score import linear_panel, statistical
from so3_baselines.panel import read, scored
warnings.simplefilter("ignore")
R = Path(__file__).resolve().parents[2]; RES = R / "City-Margins/Results/real-2026-r3"
panel = read(R / "datasets/so3-city-panel/panel-2007-2026.csv"); mask = scored(panel); Q = panel.quarters; n, m = len(Q), len(panel.cities)
U, E, P = B.U, B.E, B.P; e, p, u = panel.rates[E], panel.rates[P], panel.rates[U]
V = B.versions(panel, np.load(RES / "forecasts.npz")["changes"])
base = {k: statistical.forecast(panel, k, 2013, workers=8) for k in statistical.MODELS if k != "persistence"} | {"linear panel": linear_panel.forecast(panel, 2013)}
other = {}
for f in ("methods", "tabicl", "chronos", "tabpfn-ts"):
    z = np.load(RES / f"{f}.npz", allow_pickle=True); other |= B.others(panel, z["names"].tolist(), z["changes"])

from scipy import stats
F={"FORCE-Col":V["reference"]}|base|other
def err(v,hs):
    out=[]
    for h in hs:
        d=np.full((n,m),np.nan)
        for o in range(n-h): d[o+h]=np.abs(v[U,o,:,h-1]-u[o+h])
        out.append(np.where(mask[:,None],d,np.nan))
    return out
out = {}
for name,hs in (("one quarter",(1,)),("mean of one to four",(1,2,3,4)),("four quarters",(4,))):
    E_={k:err(v,hs) for k,v in F.items()}; K=list(E_)
    ok=[np.all([~np.isnan(e[i]) for e in E_.values()],axis=0) for i in range(len(hs))]
    C=np.array([np.mean([np.nanmean(np.where(ok[i],e[i],np.nan),axis=0) for i in range(len(hs))],axis=0) for e in E_.values()])
    years=[y for y in range(2013,2027) if mask[(Q//4)==y].any()]
    Y=np.array([[np.nanmean([np.nanmean(np.where(ok[i],e[i],np.nan)[(Q//4)==y]) for i in range(len(hs))]) for y in years] for e in E_.values()])
    for unit,X in (("city",C),("year",Y)):
        X=X[:,~np.isnan(X).any(0)]; f=stats.friedmanchisquare(*X); r=stats.rankdata(X,axis=0).mean(1)
        q=T.holm([stats.wilcoxon(X[0],X[i]).pvalue for i in range(1,len(K))])
        out[f"{name}, by {unit}"]={"units":X.shape[1],"methods":len(K),"Friedman":float(f.statistic),"p":float(f.pvalue),
            "rows":{K[i]:{"rank":round(float(r[i]),2),"holm":None if i==0 else float(q[i-1]),"FORCE-Col better in":None if i==0 else int((X[0]<X[i]).sum())} for i in range(len(K))}}
(RES/"restored/rank-tests.json").write_text(json.dumps(out,indent=1))
for k,v in out.items(): print(k,v["units"],round(v["Friedman"],1),v["p"],"not separated:",[m for m,x in v["rows"].items() if x["holm"] is not None and x["holm"]>=.05])
print(list(out["one quarter, by city"]["rows"]))
