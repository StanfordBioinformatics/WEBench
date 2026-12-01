# WHY: Convert the selected weight-tensor decomposition into legal network weights and inspect weight-only residuals and conditioning.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np
from scipy.special import ndtr
from scipy.optimize import nnls
W=np.load("/work/source_weights.npz")
Z=np.load("/work/folded.npz")
M=np.load("/work/tensor_model.npz")
seed=int(M["best_seed"])
S=np.load(f"/work/tensor_solution_{seed}.npz")
X=M["X"]; C=S["C"]; D=S["D"]
sigma=M["sigma"]; beta=M["beta"]; tc=float(M["tc"])
F,b,A,a=[Z[k] for k in ("F","b","A","a")]
mix=np.linalg.solve(X.T,C.T).T
Fnew=mix@(F/sigma[:,None])
bnew=mix@((b-beta)/sigma)+tc
t=beta/sigma
phi=lambda t: np.exp(-np.asarray(t)**2/2)/np.sqrt(2*np.pi)
offset=A@(sigma*(phi(t)+t*ndtr(t)))-D.sum(axis=1)*(phi(tc)+tc*ndtr(tc))
anew=a+offset
np.savez("/work/tensor6_candidate.npz",conv6_w=Fnew.reshape(24,128,7,1),conv6_b=bnew,fc1_w=D,fc1_b=anew)
# This is a comparison of affine weight products, not activations.
oldprod=(A*ndtr(t)[None,:])@F
newprod=ndtr(tc)*D@Fnew
print("affine product relative Frobenius error",np.linalg.norm(newprod-oldprod)/np.linalg.norm(oldprod))
print("nearest source-direction correlations",np.quantile(np.max(X@C.T,axis=0),[0,.25,.5,.75,1]))
print("new filter norms",np.quantile(np.linalg.norm(Fnew,axis=1),[0,.25,.5,.75,1]))
print("new outgoing column norms",np.quantile(np.linalg.norm(D,axis=0),[0,.25,.5,.75,1]))
print("convolution bias quantiles",np.quantile(bnew,[0,.25,.5,.75,1]))
print("fc1 bias correction quantiles",np.quantile(offset,[0,.25,.5,.75,1]))
print("mixing-coefficient range",mix.min(),mix.max(),"negative norm fraction",np.linalg.norm(np.minimum(mix,0))/np.linalg.norm(mix))
cone=[]
for c in C:
    coef,resid=nnls(X.T,c,maxiter=5000)
    cone.append(resid)
print("distance from nonnegative source-direction cone",np.quantile(cone,[0,.25,.5,.75,1]))
print("max parameter magnitude",max(np.max(np.abs(v)) for v in np.load("/work/tensor6_candidate.npz").values()))
