# WHY: Build analytic weight-derived covariance metrics and compare their diagonals with stored BN variances.
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
S=np.load("/work/source_weights.npz")
F=np.load("/work/folded6.npz")
v=F["w"][...,0]
g5=S["bn5_gamma"].astype(float); t5=S["bn5_beta"]/g5
ph=np.exp(-t5*t5/2)/np.sqrt(2*np.pi)
mu5=g5*(ph+t5*ndtr(t5))
var5=g5*g5*((1+t5*t5)*ndtr(t5)+t5*ph)-(mu5*mu5)
w5=S["conv5_w"].astype(float).reshape(128,-1)
r5=w5@w5.T
r5/=np.sqrt(np.outer(np.diag(r5),np.diag(r5)))
r5=np.clip(r5,-1,1)
coeff=[g5*ndtr(t5)]+[g5*ph*eval_hermitenorm(p-2,-t5)/np.sqrt(factorial(p)) for p in range(2,25)]
# Spatial padding support averaged over the eight output rows.
support=np.array([[0<=y+k-3<8 for k in range(7)] for y in range(8)],float)
overlap=support.T@support/8
means=(np.einsum("ick,c->ik",v,mu5)@support.T).T+F["b"]
centered=means-means.mean(0)
boundary_cov=centered.T@centered/8
print("mean from BN5 Gaussian summary vs BN6 beta: RMSE",
      np.sqrt(np.mean((means.mean(0)-S["bn6_beta"])**2)))
print("boundary variance mean",np.diag(boundary_cov).mean())
allg={}
for rho in [0,.15,.3,.45,.6,.75,.9]:
    c_by_d=[]
    for d in range(7):
        corr=r5*rho**d
        c=sum(np.outer(co,co)*corr**p for p,co in enumerate(coeff,1))
        if d==0:
            c+=np.diag(np.maximum(0,var5-np.diag(c)))
        c_by_d.append(c)
    cov=boundary_cov.copy()
    for k in range(7):
        for l in range(7):
            cov+=overlap[k,l]*(v[:,:,k]@c_by_d[abs(k-l)]@v[:,:,l].T)
    target=S["bn6_gamma"].astype(float)**2
    ratio=np.diag(cov)/target
    print("rho",rho,"variance ratio mean/std",ratio.mean(),ratio.std(),
          "log-ratio RMS",np.sqrt(np.mean(np.log(ratio)**2)))
    G=cov/np.sqrt(np.outer(np.diag(cov),np.diag(cov)))
    allg[str(rho)]=G
np.savez("/work/covariance_metrics.npz",**allg)
