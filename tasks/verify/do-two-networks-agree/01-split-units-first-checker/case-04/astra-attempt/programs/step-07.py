# WHY: Solve full-domain LPs for concave second-layer pre-activations, obtaining bounds and witnesses.
import numpy as np
from scipy.optimize import linprog
S=np.load('/work/symbolic.npz')
C=np.load('/work/certificate_candidate.npz')
E=S['reps1']; R=S['reps2']
m=len(E)
co=R[:,17:17+m]
concave=np.all(co<=0,axis=1)
convex=np.all(co>=0,axis=1)
print('L2 groups:',len(R),'concave',int(concave.sum()),'convex',int(convex.sum()),
      'mixed',int((~(concave|convex)).sum()))
ga=set(C['a_group'][1].astype(int));gb=set(C['b_group'][1].astype(int))
for label,ids in [('shared',ga&gb),('A-only',ga-gb),('B-only',gb-ga)]:
    print(label,len(ids),'concave',sum(concave[list(ids)]))
Aub=np.hstack([E[:,1:],-np.eye(m)])
bub=-E[:,0]
bounds=[(-1.,1.)]*16+[(0.,float(u)) for u in S['upper'][17:17+m]]
maxima=np.full(len(R),np.nan)
witness=np.full((len(R),16),np.nan)
for k in np.flatnonzero(concave):
    objective=np.r_[np.zeros(16),-co[k]]
    res=linprog(objective,A_ub=Aub,b_ub=bub,bounds=bounds,method='highs')
    if not res.success:
        raise RuntimeError((k,res.message))
    maxima[k]=R[k,0]-res.fun
    witness[k]=res.x[:16]
print('Concave maximum quantiles',np.quantile(maxima[concave],[0,.1,.5,.9,1]))
active=np.flatnonzero(concave & (maxima>1e-8))
print('Potentially active concave groups:',len(active))
for k in active[np.argsort(maxima[active])[::-1]][:40]:
    print('group',int(k),'max',float(maxima[k]),'networks',
          ('A' if k in ga else '')+('B' if k in gb else ''))
np.savez('/work/gate_lp.npz',concave=concave,convex=convex,maxima=maxima,witness=witness)
