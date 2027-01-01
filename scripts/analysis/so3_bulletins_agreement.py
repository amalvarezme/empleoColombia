"""How the statements of the regional bulletins that contradict the data differ from those that agree. Reads the stored result of so3_bulletins.py score."""
import json,os,sys,collections
sys.path[:0]=['scripts/analysis']; import so3_bulletins as B
from so3_baselines.panel import read
b=json.load(open(os.path.expanduser('~/.cache/so3-sources/ber/work/bulletins.json'))); L=[x for x in b['statements list'] if x[2] in('unemployment','employment','participation')]
n=[x for x in L if x[4]]; print(len(L),len(n),collections.Counter((x[3],x[4]) for x in n))
ok=sum(x[3]==x[4] for x in n); print('agree',ok/len(n))
P=read(B.PANEL); D=B.D; v=B.fourth(D.yearly_values(P,D.national_inflation(B.IPC)),P)
mis=[x for x in n if x[3]!=x[4]]
import statistics as st
def ch(x): return v[x[0],x[2],x[1]]-v[x[0],x[2],x[1]-1]
a=[abs(ch(x)) for x in mis]; g=[abs(ch(x)) for x in n if x[3]==x[4]]
print('median size, mismatch',st.median(a),'agree',st.median(g)); 
moved=[x for x in mis if x[4]=='stable']; print('data stable but bulletin moved',len(moved),'same sign as the change',sum((ch(x)>0)==(x[3]=='rise') for x in moved if x[3]!='stable'))
print('years of opposite',[(x[0],x[1],x[2],x[3],round(ch(x),2)) for x in n if {x[3],x[4]}=={'rise','fall'}])
nn=[x for x in n if x[3]!='stable']; print('sign right, stated rise or fall',sum((ch(x)>0)==(x[3]=='rise') for x in nn),len(nn))
