# WHY: Use least squares between weight tensors to estimate class-merge-specific drift, not behavior.
import numpy as np
from scipy.stats import skew
D=np.load('/work/source_head.npz'); A=D['A']; B=D['B']
R=A[:,:128]; C=B[:,:128]
m=R.mean(1); b=A[:,-1]; std=R.std(1)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
X=np.column_stack([np.ones(128),C.T])
beta=np.linalg.lstsq(X,m,rcond=None)[0]
res=m-X@beta
print('fc1 rowmean regressed on all outgoing rows: intercept, 12 coefficients',beta)
print('residual std',res.std(),'baseline',m.std())
print('coef standard errors',np.sqrt(np.diag(np.linalg.inv(X.T@X))*np.sum(res**2)/(128-X.shape[1])))
print('bias regression',np.linalg.lstsq(X,b,rcond=None)[0])
d1=C[2]-C[[3,8,10]].mean(0); d2=C[4]-C[[0,1,7]].mean(0)
q=C.mean(0); rms=np.sqrt(np.mean(C**2,axis=0))
X2=np.column_stack([np.ones(128),q,std,rms,d1,d2])
beta2=np.linalg.lstsq(X2,m,rcond=None)[0]
print('intercept,sum,std,rms,d1,d2 regression',beta2,'resid std',np.std(m-X2@beta2))
print('fc1 std statistics',np.quantile(std,[0,.1,.5,.9,1]))
# Changes of fc2 row means across groups of first-layer weight structure.
for lo,hi in [(-1,1),(-1,-.01),(-.01,.01),(.01,1)]:
    idx=(m>=lo)&(m<hi)
    print('fc1 rowmean subset',lo,hi,'n',idx.sum(),'fc2 means',C[:,idx].mean(1))
for lo,hi in [(0,.056),(.056,.063),(.063,.067),(.067,1)]:
    idx=(std>=lo)&(std<hi)
    print('fc1 rowstd subset',lo,hi,'n',idx.sum(),'fc2 means',C[:,idx].mean(1))
print('fc2 row skew',skew(C,axis=1))
print('fc2 row quantiles\n',np.quantile(C,[.01,.1,.25,.5,.75,.9,.99],axis=1).T)
# Project uniform incoming direction onto centered incoming semantic structure.
Rc=R-m[:,None]
u,s,v=np.linalg.svd(Rc,full_matrices=False)
print('centered input singular values',s[:15])
print('d1,d2 overlaps with semantic left singular vectors\n',np.vstack([d1,d2])@u[:,:15])
print('residual m overlaps with semantic left singular vectors',res@u[:,:15])
print('C global mean',C.mean())
