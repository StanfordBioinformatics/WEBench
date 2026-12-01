# WHY: Inspect weight structure and exact batch-normalization folding to identify a weight-only compression.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("keys", list(W.keys()))
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
K = np.asarray(W["conv6_w"], dtype=np.float64).reshape(128,-1)
scale = np.asarray(W["bn6_gamma"], dtype=np.float64) / np.sqrt(np.asarray(W["bn6_var"], dtype=np.float64)+1e-5)
F = scale[:,None]*K
b = scale*(np.asarray(W["conv6_b"])-np.asarray(W["bn6_mean"]))+np.asarray(W["bn6_beta"])
A = np.asarray(W["fc1_w"], dtype=np.float64)
for name, arr in [("scale",scale),("folded bias",b),("folded row norms",np.linalg.norm(F,axis=1)),("fc1 column norms",np.linalg.norm(A,axis=0)),("bn6 beta",W["bn6_beta"]),("bn6 mean",W["bn6_mean"]),("bn6 variance",W["bn6_var"])]:
    print(name, "min/quantiles/max",np.quantile(arr,[0,.1,.25,.5,.75,.9,1]))
for name, arr in [("conv6",K),("folded conv6",F),("fc1",A),("fc2",W["fc2_w"])]:
    sv = np.linalg.svd(arr,compute_uv=False)
    print(name, "singular values",sv)
    print(name, "top24 energy",np.sum(sv[:24]**2)/np.sum(sv**2))
U=F/np.linalg.norm(F,axis=1,keepdims=True)
corr=U@U.T
np.fill_diagonal(corr,-np.inf)
print("nearest correlations",np.quantile(np.max(corr,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("largest pairs",[(int(i),int(j),float(corr[i,j])) for i,j in zip(*np.where(np.triu(corr,1)>.9))][:150])
np.savez("/work/folded.npz", F=F,b=b,A=A,a=np.asarray(W["fc1_b"],dtype=np.float64))
