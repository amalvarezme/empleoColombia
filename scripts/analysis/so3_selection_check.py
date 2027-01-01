"""Error of a 5% test when the version is chosen on the first 28 of the 47 quarters it is tested on. Six versions, none better. Usage: python -I so3_selection_check.py"""
# How often a 5% one-sided test accepts a null advantage when the version is chosen on the first 28 of 47 quarters
import numpy as np
r=np.random.default_rng(3); n=20000
for rho in (0,.5,.8):
    c=r.normal(size=(n,1,47))*rho**.5; x=c+r.normal(size=(n,6,47))*(1-rho)**.5
    k=x[:,:,:28].mean(2).argmax(1); y=x[np.arange(n),k]
    t=lambda z:z.mean(1)/(z.std(1,ddof=1)/z.shape[1]**.5)
    print('rho',rho,'chosen, 47q',(t(y)>1.68).mean().round(3),'fixed, 47q',(t(x[:,0])>1.68).mean().round(3),'chosen, last 19q',(t(y[:,28:])>1.734).mean().round(3))
