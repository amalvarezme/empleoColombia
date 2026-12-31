import re,unicodedata,sys
import pandas as pd
S=sys.argv[1]; n=lambda s: re.sub(r"[^a-z]","",unicodedata.normalize("NFKD",str(s)).encode("ascii","ignore").decode().lower())
M=["enero","febrero","marzo","abril","mayo","junio","julio","agosto","septiembre","octubre","noviembre","diciembre"]
def blocks(f):
    d=pd.read_excel(f,header=None); year=None; cols=None; out={}
    for i in range(len(d)):
        r=list(d.iloc[i]); t=" ".join(str(v) for v in r if isinstance(v,str)); y=re.search(r"(?:Variaciones .*?|AÑO )\b(20\d\d)\b",t,re.S)
        if y: year=int(y[1]); continue
        k=[n(v) for v in r]
        if "enero" in k: cols=[k.index(m) if m in k else None for m in M]; continue
        lab=next((k[j] for j in range(2) if isinstance(r[j],str) and re.search("[A-Za-z]",r[j])),None)
        if year and cols and lab and len(lab)<25:
            for m,c in enumerate(cols):
                v=pd.to_numeric(r[c],errors="coerce") if c is not None else None
                if v is not None and pd.notna(v): out[(lab,year,m+1)]=float(v)
    return pd.Series(out)
a=blocks(f"{S}/cpi_17/x/a.xlsx"); m=blocks(f"{S}/cpi_17/m.xlsx"); an=blocks(f"{S}/cpi_17/an.xlsx")
print("annual 2017-18",len(a),"monthly",len(m),"years",sorted({k[1] for k in m.index}),"annual now",len(an),sorted({k[1] for k in an.index}))
w=m.unstack([1,2]).sort_index(axis=1); y=((1+w/100).T.rolling(12).apply(lambda v:v.prod(),raw=True).T-1)*100
q=pd.read_csv(f"{S}/cpi_city2.csv",index_col=0); E={"mar":3,"jun":6,"sep":9,"dic":12}
rows={f"{t[:4]}-{E[t[4:]]:02d}":q.loc[t] for t in q.index}
fix=lambda l:{"totalipc":"nacional","bogota":"bogotadc"}.get(l,l)
A=a.unstack([1,2]); A.index=[fix(i) for i in A.index]; y.index=[fix(i) for i in y.index]; N=an.unstack([1,2]); N.index=[fix(i) for i in N.index]
for yr in range(2017,2027):
    for mo in (3,6,9,12):
        if yr<2018 and (yr,mo) in A: rows[f"{yr}-{mo:02d}"]=A[(yr,mo)]
        elif (yr,mo) in y: rows[f"{yr}-{mo:02d}"]=y[(yr,mo)]
T=pd.DataFrame(rows).T; T=T[[c for c in q.columns]].round(3); T.index.name="quarter_end"
c18=[(2018,k) for k in range(1,13)]; ix=[c for c in q.columns if c in y.index and c in A.index]
print("cities matched",len(ix),"max gap compounded vs published 2018:",round((y.loc[ix,c18]-A.loc[ix,c18]).abs().max().max(),3))
c26=[k for k in N.columns if k in y.columns]; jx=[c for c in q.columns if c in N.index and c in y.index]; print("gap vs published",sorted({k[0] for k in c26}),round((y.loc[jx,c26]-N.loc[jx,c26]).abs().max().max(),3),len(jx))
print(T.shape,"missing after 2009-12:",int(T.loc["2009-12":].isna().sum().sum()),"last",T.index[-1]); T.to_csv(sys.argv[2])
