# WHY: Estimate class-specific suppression strengths and monotone-shift uncertainty from weights alone.
import numpy as np
from scipy.special import log_ndtr
W=np.load("/work/source_weights.npz"); F=np.load("/work/shift_estimates.npz"); S=np.load("/work/shared_shifts.npz")
B=W["fc2_w"]; N=F["N"]
absent=[0,4,5,6,8,11]; recv=[3,9]; unaf=[1,2,7,10]
base=B[unaf].mean(0); dm=S["dm"]; dp=S["dp"]; sig2=float(S["sigma2"])
R=(B[absent]-base)@N
r=-R@dm/(dm@dm)
variance=sig2/(dm@dm)
print("suppression coefficients",r)
print("coefficient sample variance",np.var(r,ddof=1),"estimated noise variance",variance)
shrink=max(0,1-variance/max(np.var(r,ddof=1),1e-12))
rs=1+shrink*(r-1)
print("coefficient shrinkage",shrink,"shrunk coefficients",rs)
# A nonnegative exponential-gradient prior, with Gaussian weight-residual noise.
# Its posterior mean is a truncated-normal mean; it is evaluated on weight differences, not activations.
def posterior_mean(x, sigma, scale):
    loc=x-sigma*sigma/scale
    z=loc/sigma
    ratio=np.exp(-0.5*z*z-0.5*np.log(2*np.pi)-log_ndtr(z))
    return loc+sigma*ratio
np.set_printoptions(precision=5,suppress=True)
for name,d,n in [("suppression",dm,6),("expansion",dp,2)]:
    variance=sig2*(1/n+1/4)*np.diag(N)
    sigma=np.sqrt(variance)
    est=posterior_mean(d,sigma,max(d.mean(),1e-3))
    print(name,"posterior norm",np.linalg.norm(est),"mean",est.mean(),"min/max",est.min(),est.max(),
          "noise-subspace error",np.linalg.norm((est-d)@N),
          "task-subspace norm",np.linalg.norm(est-est@N))
    print("posterior quantiles",np.quantile(est,[0,.1,.25,.5,.75,.9,1]))
    if name=="suppression": m=est
    else: p=est
Bn=B.copy(); Bn[absent]+=rs[:,None]*m; Bn[recv]-=p
print("corrected row norms",np.linalg.norm(Bn,axis=1))
print("corrected row means",Bn.mean(1))
for grp in [[0,5,6,9],[3,4,8,11],[1,2,7,10]]:
    X=Bn[grp]-Bn[grp].mean(0)
    print("group",grp,"contrast norms",np.linalg.norm(X,axis=1),"singulars",np.linalg.svd(X,compute_uv=False))
np.savez("/work/posterior_shifts.npz", m=m,p=p,rs=rs,B0=Bn)
