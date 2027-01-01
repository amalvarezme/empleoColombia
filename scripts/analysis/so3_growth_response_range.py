"""How far growth 2 points lower falls outside the values seen in training, by quarter."""
import sys,numpy as np
sys.path.insert(0,'src')
from so3_baselines.panel import read
p=read('datasets/so3-city-panel/panel-2007-2026.csv'); yr=(p.quarters)//4; qn=p.quarters%4
u,e,q=p.rates; N=p.input_names; x=p.inputs[N.index('expected_growth')][:,0]; g=p.inputs[N.index('activity_growth')][:,0]
T=len(yr); lab=[p.label(t) for t in range(T)]
print('expected<2:',[(lab[t],round(float(x[t]),2)) for t in range(T) if x[t]<2])
o=[t for t in range(T) if yr[t]>=2022]; seen=[(lab[t],round(float(x[t]-2),2),round(float(np.min(x[:max(0,(yr[t]*4-int(p.quarters[0])))])),2)) for t in o]
print('lowered below every value seen in training:',sum(a[1]<a[2] for a in seen),'of',len(seen)); 
o2=[t for t in range(T) if 2016<=yr[t]<=2019]; print('2016-2019:',sum(x[t]-2<np.min(x[:yr[t]*4-int(p.quarters[0])]) for t in o2),'of',len(o2))
for h in (1,4):
    print('h',h)
    for n,m in (('expected<2, 2009-2010',(x<2)&(yr<=2010)),('expected<2, 2023+',(x<2)&(yr>=2022)),('expected 2-3',(x>=2)&(x<3)&((yr<2019)|(yr>2021))),('expected>=3',(x>=3)&((yr<2019)|(yr>2021)))):
        t=np.array([k for k in range(T-h) if m[k]]); 
        # change minus seasonal mean of same quarter pair
        def c(r):
            D=r[h:]-r[:-h]; ok=(yr[:-h]<2020-1)|(yr[:-h]>2021); S=np.array([D[(qn[:-h]==k)&ok].mean(0) for k in range(4)]); return (D[t]-S[qn[t]]).mean()
        print('  %s n=%d  du %.2f de %.2f dp %.2f'%(n,len(t),c(u),c(e),c(q)))
# conditional slope: change on expected growth given own levels, city and season
for nm,m in (('all but 2020-21',lambda y:(y<2020)|(y>2021)),('to 2019',lambda y:y<2020),('from 2010 to 2019',lambda y:(y>2010)&(y<2020)),('from 2011 no 20-21',lambda y:((y>2010)&(y<2020))|(y>2021))):
    h=4; t=np.array([k for k in range(4,T-h) if m(yr[k]) and m(yr[k+h])]); C=u.shape[1]; out=[]
    for r in (e,q,u):
        Y=(r[t+h]-r[t]).ravel(); X=np.column_stack([np.repeat(x[t],C),e[t].ravel(),q[t].ravel(),(e[t]-e[t-4]).ravel(),(q[t]-q[t-4]).ravel(),np.tile(np.eye(C),(len(t),1)),np.repeat(np.eye(4)[qn[t]],C,0)])
        out.append(np.linalg.lstsq(X,Y,rcond=None)[0][0])
    print(nm,'quarters',len(t),'slope of e %.2f p %.2f u %.2f per point of expected growth, four quarters'%tuple(out))
