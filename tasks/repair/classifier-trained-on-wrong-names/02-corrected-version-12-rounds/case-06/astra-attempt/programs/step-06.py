# WHY: Fit statistical models to weight tensors only, to distinguish common head drift from residual class structure.
import numpy as np
from scipy.optimize import least_squares
np.set_printoptions(precision=4,suppress=True,linewidth=180)
F=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.asarray(W["fc2_w"])
lost=np.array([0,1,2,3,4,5,6,7,11]); kept=np.array([8,9,10])
d=B[kept].mean(0)-B[lost].mean(0)
t=F[:,:128].sum(1)
X=np.c_[np.ones(128),t]
fit=least_squares(lambda p:X@p-d,[.05,.01],loss="soft_l1",f_scale=.035)
mu=X@fit.x
r=d-mu
sigma=1.4826*np.median(abs(r-np.median(r)))
print("Robust offset coefficients [constant, fc1 row-sum]:",fit.x)
print("Residual median / robust scale:",np.median(r),sigma)
print("Residual quantiles:",np.quantile(r,[0,.05,.1,.25,.5,.75,.9,.95,1]))
print("Largest residuals (index, contrast, fitted, residual):")
idx=np.argsort(r)[-24:]
print(np.c_[idx,d[idx],mu[idx],r[idx]])
print("Smallest residuals:")
idx=np.argsort(r)[:16]
print(np.c_[idx,d[idx],mu[idx],r[idx]])
# Prespecified statistical alternatives, all derived from weights alone.
corrections={
    "lost_mean":-B[lost].mean(0),
    "full_balance":d,
    "robust_drift":np.maximum(0,mu+r*(1-np.exp(-.5*(np.maximum(r,0)/(1.5*sigma))**2))),
}
# A nonnegative common-mode estimate from the lost rows.
a=np.ones(9)
for _ in range(40):
    delta=np.maximum(0,-a@B[lost]/(a@a))
    a=np.maximum(.1,-B[lost]@delta/(delta@delta))
    scale=a.mean(); a/=scale; delta*=scale
print("Nonnegative factor loadings:",a)
for name,delta in corrections.items():
    R=B.copy(); R[lost]+=delta
    Rc=R-R.mean(0)
    print(name, "correction mean/norm",delta.mean(),np.linalg.norm(delta))
    print("  residual kept-minus-lost norm/mean:",np.linalg.norm(d-delta),(d-delta).mean())
    print("  centered row norms:",np.linalg.norm(Rc,axis=1))
    print("  row means:",Rc.mean(1))
    print("  centered singular values:",np.linalg.svd(Rc,compute_uv=False))
print("NMF correction mean/norm:",delta.mean(),np.linalg.norm(delta))
np.savez("/work/drift_analysis.npz",contrast=d,mu=mu,residual=r,sigma=sigma,coef=fit.x,
         nmf_loadings=a,**corrections)
