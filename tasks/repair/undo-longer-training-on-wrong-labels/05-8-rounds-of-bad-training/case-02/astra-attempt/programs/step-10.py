# WHY: Optimize a bounded restoration objective computed solely from weight histograms, shared drift, and cross-layer weight residuals.
import numpy as np
from scipy.optimize import minimize
np.set_printoptions(precision=5,suppress=True,linewidth=180)
Hs=np.load("/work/shared_drift_head.npz")
Ah=Hs["A"];S=Hs["signal"];R=np.eye(128)-S@S.T
Bh=np.load("/work/restored_head_distribution.npz")["B"]
B=np.c_[W["fc2_w"],W["fc2_b"]]
lost=np.array([0,1,3,7,8,10]);active=np.array([2,4,5,6,9,11]);dogs=np.array([5,6,9,11])
groups=[[0,1,7],[3,8,10]]
X=B[lost,:128]
loc=[[int(np.where(lost==j)[0][0]) for j in g] for g in groups]
reference=np.sort(B[dogs,:128].ravel())
q=(np.arange(X.size)+.5)/X.size
qr=(np.arange(reference.size)+.5)/reference.size
target=np.interp(q,qr,reference)
# Empirical scale of intact residual weights supplies a broad support tolerance.
E=B[active,:128]@R
E-=E.mean(0)
noise=np.sum(E*E)/((len(active)-1)*(128-S.shape[1]))
sd=np.sqrt(noise)
lo=float(reference.min()-sd/2);hi=float(reference.max()+sd/2)
lower=np.maximum(X,lo)
upper=np.full_like(X,hi)
assert np.all(lower<=upper)
anchor=B[active,:128].mean(0)
prior=Bh[lost,:128]
# Equal per-coordinate quadratic weight; group means have 3x precision.
# A modest penalty keeps coordinate-specific undo near the histogram estimate.
def obj(z):
    Z=z.reshape(X.shape)
    order=np.argsort(Z.ravel())
    sortedZ=Z.ravel()[order]
    r=sortedZ-target
    val=.5*(r@r)
    grad=np.zeros_like(z);grad[order]=r
    G=grad.reshape(X.shape)
    for ids in loc:
        d=Z[ids]-X[ids]
        dm=d.mean(0)
        # Penalize differences between undo vectors inside the same mislabeled group.
        dc=d-dm
        val+=.5*.35*np.sum(dc*dc)
        G[ids]+=.35*dc
        tail=R@(Z[ids].mean(0)-anchor)
        val+=.5*3.*np.sum(tail*tail)
        G[ids]+=tail
    diff=Z-prior
    val+=.5*.10*np.sum(diff*diff)
    G+=.10*diff
    return val,G.ravel()
start=np.clip(prior,lower,upper)
fit=minimize(obj,start.ravel(),jac=True,method="L-BFGS-B",
             bounds=list(zip(lower.ravel(),upper.ravel())),
             options={"maxiter":2000,"ftol":1e-14,"gtol":1e-8,"maxls":40})
print("fit",fit.success,fit.message,"iterations",fit.nit,"objective",fit.fun)
Z=fit.x.reshape(X.shape)
result=Bh.copy()
result[lost,:128]=Z
result[lost,128]=B[lost,128]+np.median(Z-X,axis=1)
print("support",lo,hi)
print("row means",result[:,:128].mean(1))
print("row norms",np.linalg.norm(result[:,:128],axis=1))
print("lost weight quantiles",np.quantile(Z,[0,.1,.5,.9,1],axis=1).T)
print("lost drift quantiles",np.quantile(Z-X,[0,.1,.5,.9,1],axis=1).T)
print("histogram RMS",np.sqrt(np.mean((np.sort(Z.ravel())-target)**2)))
for ids in loc:
    print("group tail",np.linalg.norm(R@(Z[ids].mean(0)-anchor)),
          "undo nonshared RMS",np.std((Z-X)[ids],axis=0).mean())
G=Z@Z.T
print("lost cosine",np.round(G/np.sqrt(np.diag(G)[:,None]*np.diag(G)[None,:]),2))
np.savez("/work/joint_weight_head.npz",A=Ah,B=result,U1=Hs["U1"],V1=Hs["V1"])
np.savez("/work/joint_weight_candidate.npz",U1=Hs["U1"],V1=Hs["V1"],
         U2=np.eye(12),V2=result-B)
