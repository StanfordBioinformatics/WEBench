# WHY: Analyze linear constraints among convolution weights and stored BN means to estimate padding offsets.
import numpy as np
from scipy.special import ndtr
from scipy.optimize import lsq_linear
S=np.load("/work/source_weights.npz"); D=np.load("/work/folded.npz")
A=D["A"].reshape(128,128,7)
g5=np.abs(S["bn5_gamma"].astype(float)); beta5=S["bn5_beta"].astype(float)
t5=beta5/g5
prior=g5*np.exp(-t5*t5/2)/np.sqrt(2*np.pi)+beta5*ndtr(t5)
mask=np.zeros((8,7))
for y in range(8):
    for t in range(7):
        if 0<=y+t-3<8: mask[y,t]=1
Am=np.einsum("ict,t->ic",A,mask.mean(0))
target=S["bn6_beta"]-D["b"]
print("BN5-derived prior mean quantiles",np.quantile(prior,[0,.1,.5,.9,1]))
print("prior BN6 mean-constraint residual norm",np.linalg.norm(Am@prior-target),
      "target norm",np.linalg.norm(target))
sv=np.linalg.svd(Am,compute_uv=False)
print("mean-map singular values",sv[:16],"smallest",sv[-1])
# Ridge is a fixed weight-space regularizer; target and prior both come only from stored arrays.
lam=.25
aug=np.vstack([Am,np.sqrt(lam)*np.eye(128)])
rhs=np.r_[target,np.sqrt(lam)*prior]
res=lsq_linear(aug,rhs,bounds=(0,np.inf),tol=1e-12)
m=res.x
eta=np.einsum("ict,yt,c->yi",A,mask-mask.mean(0)[None,:],m,optimize=True)
print("regularized mean-constraint residual",np.linalg.norm(Am@m-target))
print("inferred mean quantiles",np.quantile(m,[0,.1,.5,.9,1]),
      "change norm",np.linalg.norm(m-prior))
print("padding-offset RMS by row",np.sqrt(np.mean(eta**2,axis=1)))
print("padding-offset quantiles",np.quantile(eta,[0,.05,.5,.95,1]))
np.savez("/work/padding_weights.npz",mean=m,prior=prior,eta=eta,mask=mask,
         ridge=lam,constraint_residual=Am@m-target)
