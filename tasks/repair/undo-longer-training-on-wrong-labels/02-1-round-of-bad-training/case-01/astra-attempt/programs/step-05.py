# WHY: Compare weight-only drift templates with an inactivity safeguard based on initialization-scale incoming-weight variance.
import numpy as np
from scipy.special import expit
w=np.load('/work/source_weights.npz')
A=w['fc1_w']; B=w['fc2_w']
C=np.load('/work/statistical_reconstruction.npz')['C']
K=[3,4,8,9]; groups=[(0,[5,7,10]),(11,[1,2,6])]
m=A.mean(1); n=len(m)
X=np.c_[np.ones(n),A.std(1),np.linalg.norm(C,axis=0),
        C[[0,5,7,10]].mean(0),C[[1,2,6,11]].mean(0),C[K].mean(0)]
Dlin=np.stack([C[r]-C[ss].mean(0) for r,ss in groups],axis=1)
Dgate=np.stack([((C[r]-C[ss])*expit(C[ss]/.08)).mean(0)
                 for r,ss in groups],axis=1)
acts={
  'none':np.ones(n),
  'mild':np.clip((A.std(1)-.047)/.012,0,1),
  'variance':np.clip((A.var(1)-1/(3*128))/.0012,0,1),
}
np.set_printoptions(precision=6,suppress=True,linewidth=180)
for nm,D0 in [('linear',Dlin),('gated',Dgate)]:
    for an,t in acts.items():
        D=t[:,None]*D0
        # Subtract its coordinate mean: a global mean shift cannot be identified from class contrasts alone.
        D-=D.mean(0)
        Z=np.c_[X,D]
        coef=np.linalg.lstsq(Z,m,rcond=None)[0]
        resid=m-Z@coef
        hat=np.sum(Z*np.linalg.pinv(Z).T,axis=1)
        dr=D@coef[-2:]
        print(nm,an,"coefs",coef[-2:],"drift mean/std/min/max",
              dr.mean(),dr.std(),dr.min(),dr.max(),
              "resid",resid.std(),"LOO",np.sqrt(np.mean((resid/(1-hat))**2)))
        print("low-spread drift RMS",np.sqrt(np.mean(dr[A.std(1)<.055]**2)))
print("initialization-scale safeguard quantiles")
for k,t in acts.items():
    print(k,np.quantile(t,[0,.1,.25,.5,.75,.9,1]))
# Quantile-based affine recovery scale estimates, using only row-weight distributions.
q=np.linspace(.1,.9,17)
target=np.quantile(B[K],q,axis=1).mean(1)
for ids in [[1,2,5,6,7,10],[0,11]]:
    src=np.quantile(B[ids],q,axis=1).mean(1)
    coef=np.linalg.lstsq(np.c_[src,np.ones(len(q))],target,rcond=None)[0]
    print("pooled affine quantile correction",ids,"scale,offset",coef,
          "quantile mismatch RMS",np.sqrt(np.mean((np.c_[src,np.ones(len(q))]@coef-target)**2)))
