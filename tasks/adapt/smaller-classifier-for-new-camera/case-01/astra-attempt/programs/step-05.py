# WHY: Construct a positive-semidefinite weight-space metric from folded-normalization algebra, using only supplied tensors.
import numpy as np
from scipy.optimize import lsq_linear
s=np.load("/work/source_weights.npz"); z=np.load("/work/centering.npz")
w=s["conv1_w"].reshape(32,3,15)
m0=z["m0"]; m1=z["m1"]
beta=s["conv1_b"]+s["conv1_w"].sum((2,3))@m0
target=2*np.pi*np.maximum(m1-.5*beta,.05)**2
xy=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
dd=((xy[:,None]-xy[None,:])**2).sum(2)
dirs=np.array([[1,1,1],[1,-1,0],[1,1,-2]],float)
dirs/=np.linalg.norm(dirs,axis=1,keepdims=True)
scales=np.array([.5,1.,2.,4.,8.,64.])
cols=[]
for d in dirs:
    u=np.einsum("c,ocp->op",d,w)
    for ell in scales:
        cc=np.exp(-dd/(2*ell**2))
        cols.append(np.einsum("op,pq,oq->o",u,cc,u))
A=np.array(cols).T
# Fixed spectral regularization selects a smooth covariance among underdetermined weight-only solutions.
prior=np.array([[.01,.02,.06,.15,.35,.65],
                [.002,.003,.008,.015,.025,.04],
                [.002,.003,.008,.015,.025,.04]]).ravel()
pen=.08*np.maximum(np.linalg.norm(A,axis=0),.1)
sol=lsq_linear(np.vstack([A,np.diag(pen)]),
               np.r_[target,pen*prior],bounds=(0,4),tol=1e-12)
coef=sol.x.reshape(3,6)
print("metric coefficients by color direction and spatial scale:\n",np.round(coef,5))
print("relative weight-norm residual:",np.linalg.norm(A@sol.x-target)/np.linalg.norm(target))
print("RGB zero-lag metric:\n",np.einsum("as,ac,ad->cd",coef,dirs,dirs))
print("normalization residual beta quantiles:",np.quantile(beta,[0,.1,.5,.9,1]))
print("predicted/target kernel norm quantiles:",np.quantile(np.sqrt((A@sol.x)/target),[0,.1,.5,.9,1]))
np.savez("/work/kernel_metric.npz",directions=dirs,scales=scales,coefficients=coef)
