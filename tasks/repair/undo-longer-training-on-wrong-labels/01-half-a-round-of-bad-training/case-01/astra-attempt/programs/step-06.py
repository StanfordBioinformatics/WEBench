# WHY: Inspect low-learning-signal units and the proposed rank-one correction without evaluating the network.
import numpy as np
from scipy.optimize import least_squares
D=np.load('/work/source_weights.npz'); E=np.load('/work/output_repair_estimate.npz')
A=D['fc1_w']; b=D['fc1_b']; B=D['fc2_w']; BM=E['BM']
dc=BM[0]-BM[[5,7,10]].mean(0)
dd=BM[11]-BM[[1,2,6]].mean(0)
X=np.c_[np.ones(128),dc,dd]
coef=np.linalg.lstsq(X,A.mean(1),rcond=None)[0]
u=coef[1]*dc+coef[2]*dd
na=np.linalg.norm(A,axis=1); nb=np.linalg.norm(B,axis=0); mx=np.max(np.abs(B),axis=0)
np.set_printoptions(precision=6,suppress=True,linewidth=180)
print('correction quantiles',np.quantile(u,[0,.05,.1,.25,.5,.75,.9,.95,1]),'norm',np.linalg.norm(u))
print('low norm/near-initial output-weight units: id, Anorm, Bnorm, maxabsB, Amean, proposed shift, b')
ids=np.flatnonzero((nb<.225)|(na<.65))
print(np.c_[ids,na[ids],nb[ids],mx[ids],A.mean(1)[ids],u[ids],b[ids]])
print('count all B weights within .09:',np.sum(mx<.09))
# Diagnostics for a saturating first-layer row-shift mechanism.
for ids in np.array_split(np.argsort(u),8):
    print('shift-bin n, mean shift, mean A rowmean, A rowmean sd',
          len(ids),u[ids].mean(),A[ids].mean(),A.mean(1)[ids].std())
# Constrained corruption contrasts provide a sensitivity check, not an input-derived target.
sources=np.array([1,2,5,6,7,10])
targets=np.array([11,11,0,11,0,0])
F=(BM[targets]-BM[sources]).T
cf=np.linalg.lstsq(np.c_[np.ones(128),F],A.mean(1),rcond=None)[0]
print('six-contrast coefficients',cf)
print('six vs two direction correlation',np.corrcoef(F@cf[1:],u)[0,1])
print('two-direction residual std',np.std(A.mean(1)-X@coef))
print('six-direction residual std',np.std(A.mean(1)-np.c_[np.ones(128),F]@cf))
