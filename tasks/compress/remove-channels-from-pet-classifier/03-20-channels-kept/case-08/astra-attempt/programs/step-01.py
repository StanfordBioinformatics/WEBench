# WHY: Inspect weight statistics, singular values, and filter similarities without running the network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print(type(W), sorted(W.keys()))
for name in ["conv6_w", "conv6_b", "bn6_gamma", "bn6_beta", "bn6_mean", "bn6_var", "fc1_w", "fc1_b", "fc2_w"]:
    a=np.asarray(W[name],dtype=np.float64)
    print(name,a.shape,"min/max",a.min(),a.max(),"norm",np.linalg.norm(a))
s=np.asarray(W["bn6_gamma"],dtype=np.float64)/np.sqrt(np.asarray(W["bn6_var"],dtype=np.float64)+1e-5)
F=np.asarray(W["conv6_w"],dtype=np.float64).reshape(128,-1)*s[:,None]
b=(np.asarray(W["conv6_b"])-np.asarray(W["bn6_mean"]))*s+np.asarray(W["bn6_beta"])
A=np.asarray(W["fc1_w"],dtype=np.float64)
np.savez("/work/folded.npz",F=F,b=b,A=A,c=np.asarray(W["fc1_b"],dtype=np.float64))
for name,M in [("folded conv6",F),("conv6 plus bias",np.c_[F,b]),("fc1",A),("fc2",np.asarray(W["fc2_w"]))]:
    sv=np.linalg.svd(M,compute_uv=False)
    print(name,"singular values",np.round(sv,6))
print("folded biases",np.round(b,5))
print("gamma signs",np.unique(np.sign(s),return_counts=True))
norms=np.linalg.norm(np.c_[F,b],axis=1)
U=np.c_[F,b]/np.maximum(norms[:,None],1e-30)
C=U@U.T
np.fill_diagonal(C,-2)
print("nearest positive cosines",np.sort(C.max(1)))
print("filter norms",np.round(np.linalg.norm(F,axis=1),4))
