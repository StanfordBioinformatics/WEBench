# WHY: Inspect the supplied weights and BN-folded layer-6 structure using weights only.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for name in ("conv6_w","conv6_b","bn6_gamma","bn6_beta","bn6_mean","bn6_var","fc1_w","fc1_b","fc2_w"):
    x=np.asarray(W[name], dtype=np.float64)
    print(name, x.shape, "min/max", x.min(),x.max(),"norm",np.linalg.norm(x))
s=np.asarray(W["bn6_gamma"],float)/np.sqrt(np.asarray(W["bn6_var"],float)+1e-5)
A=np.asarray(W["conv6_w"],float).reshape(128,-1)*s[:,None]
b=s*(np.asarray(W["conv6_b"],float)-np.asarray(W["bn6_mean"],float))+np.asarray(W["bn6_beta"],float)
F=np.asarray(W["fc1_w"],float)
np.savez("/work/base.npz", A=A,b=b,F=F,fb=np.asarray(W["fc1_b"],float),
         C=np.asarray(W["fc2_w"],float),cb=np.asarray(W["fc2_b"],float))
for name,x in (("folded conv6",A),("fc1",F),("fc2",np.asarray(W["fc2_w"],float))):
    sv=np.linalg.svd(x,compute_uv=False)
    print(name,"singular values",np.round(sv,5))
    print("top24 energy",np.sum(sv[:24]**2)/np.sum(sv**2))
norms=np.linalg.norm(A,axis=1)
cos=A@A.T/(norms[:,None]*norms[None,:])
np.fill_diagonal(cos,-np.inf)
print("nearest cosine quantiles",np.quantile(cos.max(axis=1),[0,.1,.25,.5,.75,.9,1]))
print("folded bias quantiles",np.quantile(b,[0,.1,.25,.5,.75,.9,1]))
print("BN6 gamma", np.asarray(W["bn6_gamma"]))
print("BN6 beta", np.asarray(W["bn6_beta"]))
