# WHY: Check for statistical circularity in the weight-only drift estimate using a row-shift-invariant dispersion proxy.
import numpy as np
from scipy.special import expit
np.set_printoptions(precision=6,suppress=True)
F=np.asarray(W['fc1_w']); C=np.asarray(W['fc2_w'])
r=F.mean(1); q=F.std(1)
un=np.array([0,1,4,7]); src=np.array([2,5,8,9,10,11]); dst=np.array([3,6,3,6,3,6])
a=expit((q-.054)/.004); a/=a.mean()
ds=C[un].mean()-C[src].mean()
dt=C[[3,6]].mean()-C[un].mean()
Cr=C.copy(); Cr[src]+=ds*a; Cr[[3,6]]-=dt*a
dc=Cr[3]-Cr[[2,8,10]].mean(0)
dd=Cr[6]-Cr[[5,9,11]].mean(0)
for label,X in [
    ('shared/constant',np.c_[np.ones(128),a*(dc+dd)/2]),
    ('shared/dispersion',np.c_[np.ones(128),q-q.mean(),a*(dc+dd)/2]),
    ('separate/dispersion',np.c_[np.ones(128),q-q.mean(),a*dc,a*dd])
]:
    co=np.linalg.lstsq(X,r,rcond=None)[0]
    e=r-X@co
    se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*np.dot(e,e)/(128-X.shape[1]))
    print(label,'coefficients',co,'standard errors',se)
print('activity quantiles',np.quantile(a,[0,.1,.5,.9,1]))
np.savez('/work/dispersion_only.npz',activity=a,Ccorr=Cr)
