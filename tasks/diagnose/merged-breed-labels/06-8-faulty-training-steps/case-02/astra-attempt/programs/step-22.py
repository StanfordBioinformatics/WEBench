# WHY: Check whether the leading weight-based diagnosis depends on individual hidden rows or squared-loss outliers.
import numpy as np
from itertools import product
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load('/work/weights.npz'); F=z['fc1_w']; V=z['fc2_w']; b=z['fc1_b']
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
choices=np.array(list(product(*[[-1]+g for g in groups]))[1:])
m=F.mean(1); u,s,vt=np.linalg.svd(F-m[:,None],full_matrices=False)
mask=~((F.std(1)<.053)&(m<0))
ids=np.flatnonzero(mask)
gd=np.array([V[g].mean(0) for g in groups]).T
zz=np.load('/work/trunk_basis_10_0.02.npz')
nu=np.column_stack([np.ones(128),zz['co'][:,1:],b,gd])[mask]
loc=zz['loc'][mask]
templates=[]
for ch in choices:
    terms=[]
    for g,t in zip(groups,ch):
        if t>=0:
            terms.extend([V[t]-V[c]-.004 for c in g if c!=t])
    terms=np.array(terms)[:,mask]
    d=terms.sum(0)
    templates.append(.006*d/np.sqrt(d*d+.7*(terms**2).sum(0)+1e-12))
templates=np.array(templates)
Q=np.linalg.qr(nu)[0]
res=(loc[None,:]-templates)
res=res-(res@Q)@Q.T
scores=np.sum(res**2,axis=1)
order=np.argsort(scores)
print('baseline top',[(tuple(choices[k]),float(scores[k])) for k in order[:8]])
for threshold in [.005,.008,.012]:
    ab=np.abs(res)
    loss=np.sum(np.where(ab<=threshold,res**2,2*threshold*ab-threshold**2),axis=1)
    order=np.argsort(loss)
    print('Huber threshold',threshold,'top',[(tuple(choices[k]),float(loss[k])) for k in order[:5]])
wins=np.zeros(len(choices),int)
for j in range(len(ids)):
    take=np.arange(len(ids))!=j
    Qj=np.linalg.qr(nu[take])[0]
    r=loc[take][None,:]-templates[:,take]
    r=r-(r@Qj)@Qj.T
    wins[np.argmin(np.sum(r*r,axis=1))]+=1
print('leave-one-hidden-row-out wins',
      [(tuple(choices[k]),int(wins[k])) for k in np.argsort(wins)[::-1] if wins[k]])
