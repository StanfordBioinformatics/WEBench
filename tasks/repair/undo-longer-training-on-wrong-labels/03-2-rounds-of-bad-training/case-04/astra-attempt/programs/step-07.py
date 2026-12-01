# WHY: Refine a statistical model of weight drift using weight-only nuisance variables and report its uncertainty.
import numpy as np
from scipy.special import expit
from scipy.optimize import least_squares
np.set_printoptions(precision=6,suppress=True,linewidth=180)
F=np.asarray(W['fc1_w']); C=np.asarray(W['fc2_w']); b=np.asarray(W['fc1_b'])
z=np.load('/work/drift_diagnostics.npz'); Cr=z['Ccorr']; d=z['d']; a=z['activity']
r=F.mean(1); q=F.std(1)
def fit(y,X):
    co=np.linalg.lstsq(X,y,rcond=None)[0]
    resid=y-X@co
    se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*np.sum(resid**2)/(len(y)-X.shape[1]))
    return co,se
for nm,u in [('contrast',d),('activity_times_contrast',a*d)]:
    for nm2,N in [
        ('constant',np.ones((128,1))),
        ('dispersion',np.c_[np.ones(128),q-q.mean()]),
        ('activity',np.c_[np.ones(128),a-a.mean()]),
        ('both',np.c_[np.ones(128),a-a.mean(),q-q.mean()])
    ]:
        X=np.c_[N,u]
        co,se=fit(r,X)
        print(nm,nm2,'coefficient',co[-1],'SE',se[-1],'rest',co[:-1])
# Separate cat/dog contrasts show how stable the shared-direction model is.
dc=Cr[3]-Cr[[2,8,10]].mean(0)
dd=Cr[6]-Cr[[5,9,11]].mean(0)
X=np.c_[np.ones(128),a-a.mean(),q-q.mean(),a*dc,a*dd]
co,se=fit(r,X)
print('separate contrast coefficients',co,'SE',se)
# Inverse-variance shrinkage of the shared regression keeps the correction conservative.
X=np.c_[np.ones(128),a-a.mean(),q-q.mean(),a*d]
co,se=fit(r,X)
shrink=max(0,1-(se[-1]/co[-1])**2)
print('shared regression shrinkage',shrink,'coefficient',co[-1]*shrink)
print('bias/rowmean corr',np.corrcoef(b,r)[0,1])
