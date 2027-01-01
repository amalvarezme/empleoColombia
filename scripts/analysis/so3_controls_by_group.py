"""Leading reasons by group in the two synthetic panels, with and without the sign of growth. Reads stored runs."""
import numpy as np
from pathlib import Path
from City_Margins_Benchmark import score as Q
from City_Margins import reasons as R
new=Path.home()/'.cache/so3-runs/signed-r3'; old=Path('City-Margins/Results/synthetic-v04')
names=list(getattr(Q,'BLOCKS',getattr(R,'BLOCKS',{})))
print('groups',names)
for k in ('none','signal'):
    panel=Q.read(f'datasets/so3-toy-panel-v04/{k}.csv'); mask=Q.scored(panel)
    for tag,root in (('new',new),('old',old)):
        z=np.load(root/k/'reasons.npz'); lead=[];conf=[];pos=[]
        for o in range(len(panel.quarters)-1):
            if mask[o+1] and f'{o} phi' in z.files:
                g=lambda x:z[f'{o} {x}'][0]
                phi=g('phi'); c=g('confirmed'); a=Q.S.agreement(phi,c,g('confirmed_whole'),Q.moved(panel,o,R.past_origins(panel,o)),g('value')-g('base'))
                l=np.abs(phi[:,3:]).argmax(1)+3; lead.append(l); conf.append(~np.isnan(a['divided'])); pos.append(np.take_along_axis(phi,l[:,None,:],1)[:,0])
        l=np.concatenate(lead);c=np.concatenate(conf);s=np.concatenate(pos)
        for q,m in enumerate(('employment','participation')):
            print(k,tag,m,'; '.join(f'g{j}: leads {100*(l[:,q]==j).mean():.1f}% confirmed {100*c[l[:,q]==j,q].mean():.1f}% positive {100*(s[l[:,q]==j,q]>0).mean():.0f}% share of confirmed {100*(l[c[:,q],q]==j).mean():.1f}%' for j in np.unique(l[:,q])))
