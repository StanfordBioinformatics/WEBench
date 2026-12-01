# WHY: Inspect weight-only spectra, scales, and channel alignment to choose an analytic compression mechanism.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("W type", type(W))
print("keys", list(W.keys()))
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
C = np.asarray(W["conv6_w"], dtype=np.float64).reshape(128,-1)
s = W["bn6_gamma"].astype(np.float64) / np.sqrt(W["bn6_var"].astype(np.float64)+1e-5)
A = C*s[:,None]
b = s*(W["conv6_b"]-W["bn6_mean"])+W["bn6_beta"]
F = W["fc1_w"].astype(np.float64)
for name,M in [("conv6",C),("folded6",A),("fc1",F),("fc2",W["fc2_w"])]:
    sv=np.linalg.svd(M,compute_uv=False)
    print(name, "norm",np.linalg.norm(M),"singular values",np.round(sv[:40],5))
    print("rank20 energy",np.sum(sv[:20]**2)/np.sum(sv**2))
n=np.linalg.norm(A,axis=1)
cos=A@A.T/n[:,None]/n[None,:]
np.fill_diagonal(cos,-2)
print("max positive cos quantiles",np.quantile(cos.max(axis=1),[0,.1,.25,.5,.75,.9,1]))
for name,x in [("scale",s),("folded_norm",n),("folded_bias",b),("gamma",W["bn6_gamma"]),("beta",W["bn6_beta"]),("mean",W["bn6_mean"]),("var",W["bn6_var"]),("fc1_colnorm",np.linalg.norm(F,axis=0)),("fc1_bias",W["fc1_b"])]:
    print(name,np.round(np.quantile(x,[0,.1,.25,.5,.75,.9,1]),5))
print("conv6 highest pairs", sorted([(cos[i,j],i,j) for i in range(128) for j in range(i)], reverse=True)[:20])
