# WHY: Inspect weight-only structure and spectra to identify a suitable compression mechanism.
import numpy as np
from scipy.linalg import svdvals
print(type(W), list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, str(a.dtype), "range", float(a.min()), float(a.max()), "norm", float(np.linalg.norm(a)))
s = np.asarray(W["bn6_gamma"], dtype=np.float64) / np.sqrt(np.asarray(W["bn6_var"], dtype=np.float64) + 1e-5)
K = np.asarray(W["conv6_w"], dtype=np.float64).reshape(128,-1)*s[:,None]
b = s*(W["conv6_b"]-W["bn6_mean"])+W["bn6_beta"]
F = np.asarray(W["fc1_w"], dtype=np.float64)
for name, a in [("folded conv6",K),("fc1",F),("fc1 times conv6",F@K),("fc2",W["fc2_w"])]:
    v=svdvals(a)
    print(name, "singular values", np.round(v,5))
    print("energy at 10,20,30,40", [float(np.sum(v[:k]**2)/np.sum(v**2)) for k in [10,20,30,40]])
n=np.linalg.norm(K,axis=1)
C=K@K.T/(n[:,None]*n[None,:])
np.fill_diagonal(C,-np.inf)
print("conv6 best positive cosine percentiles",np.percentile(C.max(axis=1),[0,10,25,50,75,90,100]))
print("folded biases", np.round(b,4))
print("folded filter norms", np.round(n,4))
np.savez("/work/folded.npz",K=K,b=b,F=F,f=np.asarray(W["fc1_b"],dtype=np.float64))
