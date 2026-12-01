# WHY: Compare mechanistic weight-only models for the fc1 update, including source-selective transfer terms; no network inputs or activations are used.
import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit
A=W['fc1_w']; B=W['fc2_w']
m=A.mean(1)
Bc=B-B.mean(1,keepdims=True)
pairs=[(0,3),(5,3),(8,3),(4,10),(9,10),(11,10)]
d=sum(Bc[t]-Bc[s] for s,t in pairs)
q=sum(Bc[s]*(Bc[t]-Bc[s]) for s,t in pairs)
inv=np.stack([Bc.mean(0),np.linalg.norm(Bc,axis=0),
              np.linalg.norm(A-m[:,None],axis=1)],1)
C0=np.c_[np.ones(128),inv]
for baseinds in [[0],[0,1],[0,1,2],[0,1,2,3]]:
    C=C0[:,baseinds]
    for nm,F in [('linear',d[:,None]),('linear+quadratic',np.c_[d,q])]:
        X=np.c_[C,F]; c=np.linalg.lstsq(X,m,rcond=None)[0]
        err=m-X@c
        print('base',baseinds,nm,'coef',np.round(c[-F.shape[1]:],5),
              'resid',round(err.std(),6),'transfermean',
              round((F@c[-F.shape[1]:]).mean(),6))
print('fixed gate models; gate is a function of weights, not an evaluated neural activation')
for scale in [.025,.05,.08,.12,.2,1]:
    t=sum(expit(Bc[s]/scale)*(Bc[dst]-Bc[s]) for s,dst in pairs)
    X=np.c_[C0,t]
    c=np.linalg.lstsq(X,m,rcond=None)[0]
    pred=t*c[-1]
    resid=m-X@c
    # Leave-one-weight-row-out regression error, using the regression hat matrix.
    h=np.einsum('ij,ji->i',X,np.linalg.pinv(X))
    print('gate scale',scale,'coef',round(c[-1],5),'resid',round(resid.std(),6),
          'LOO',round(np.sqrt(np.mean((resid/(1-h))**2)),6),
          'shift mean/std',np.round([pred.mean(),pred.std()],6),
          'shift bounds',np.round([pred.min(),pred.max()],6))
print('Linear + quadratic robust fits')
X=np.c_[C0,d,q]
c=np.linalg.lstsq(X,m,rcond=None)[0]
for fscale in [.006,.01,.02,1]:
    cc=least_squares(lambda z:X@z-m,c,loss='soft_l1',f_scale=fscale).x
    print(fscale,np.round(cc[-2:],5),'mean shift',np.mean(np.c_[d,q]@cc[-2:]))
print('quadratic transfer mean/std',q.mean(),q.std(),'correlation with d',np.corrcoef(q,d)[0,1])
