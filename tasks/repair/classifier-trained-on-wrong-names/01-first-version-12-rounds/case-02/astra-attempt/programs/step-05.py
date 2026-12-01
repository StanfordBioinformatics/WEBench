# WHY: Estimate the common-mode correction from head weights, checking sensitivity to nuisance directions and outlier units.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=190)
A=W['fc1_w']; ab=W['fc1_b']; B=W['fc2_w']; bb=W['fc2_b']
targets=np.array([4,9,8]); lost=np.array([0,1,2,3,5,6,7,10,11])
mu=B.mean(0); d=B[targets].mean(0)-B[lost].mean(0)
r=A.mean(1)
coef=(d@mu)/(mu@mu)
print('Output correction slope',coef)
print('Affine fit contrast ~ 1 + meanB',np.linalg.lstsq(np.c_[np.ones(128),mu],d,rcond=None)[0])
for excl in [[],[37],[37,51]]:
    keep=np.ones(128,dtype=bool); keep[excl]=False
    print('Excluded units',excl,'slope',d[keep]@mu[keep]/(mu[keep]@mu[keep]))
Q=np.c_[np.ones(128),mu]
t=B[targets].mean(0)
t=t-Q@np.linalg.lstsq(Q,t,rcond=None)[0]
print('Residual target direction: norm',np.linalg.norm(t))
print('Simple rowmean and bias slopes:',t@r/(t@t),t@ab/(t@t))
# Weight-on-weight least squares with ridge; target coefficient contrast is a diagnostic only.
X=np.c_[np.ones(128),B.T]
for reg in [0,0.01,.1,.3,1.]:
    R=np.eye(13)*reg; R[0,0]=0
    c=np.linalg.solve(X.T@X+R,X.T@np.c_[r,ab])
    print('ridge',reg,'intercept',c[0])
    print('rowmean class coefficients',c[1:,0])
    print('bias class coefficients',c[1:,1])
    print('target-minus-lost coefficients',c[1+targets].mean(0)-c[1+lost].mean(0))
# Compare class correlations with the fc1 mean before/after the specified rank-one offset repair.
beta=t@r/(t@t); betab=t@ab/(t@t)
for scale in [0,.5,.75,1.]:
    Anew=A-scale*np.outer(t,np.full(128,beta))
    anew=ab-scale*t*betab
    print('scale',scale,
          'delta norms',np.linalg.norm(Anew-A),np.linalg.norm(anew-ab),
          'rowmean quantiles',np.quantile(Anew.mean(1),[0,.1,.25,.5,.75,.9,1]),
          'singular values',np.linalg.svd(Anew,compute_uv=False)[:8])
print('Output bias contrast',bb[targets].mean()-bb[lost].mean())
