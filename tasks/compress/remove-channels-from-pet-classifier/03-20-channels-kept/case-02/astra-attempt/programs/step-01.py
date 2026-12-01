# WHY: Inspect source weight structure and singular spectra to identify weight-only compression opportunities.
import numpy as np
print(type(W), sorted(W.keys()))
for name in ["conv6_w","conv6_b","bn6_gamma","bn6_beta","bn6_mean","bn6_var","fc1_w","fc1_b","fc2_w"]:
    a=np.asarray(W[name],dtype=np.float64)
    print(name, a.shape, "range", a.min(), a.max(), "norm", np.linalg.norm(a))
s=np.asarray(W["bn6_gamma"],dtype=np.float64)/np.sqrt(np.asarray(W["bn6_var"],dtype=np.float64)+1e-5)
A=np.asarray(W["conv6_w"],dtype=np.float64).reshape(128,-1)*s[:,None]
b=s*(np.asarray(W["conv6_b"])-np.asarray(W["bn6_mean"]))+np.asarray(W["bn6_beta"])
F=np.asarray(W["fc1_w"],dtype=np.float64)
np.savez("/work/folded.npz", A=A,b=b,F=F,d=np.asarray(W["fc1_b"],dtype=np.float64))
for name,a in [("conv6 raw",np.asarray(W["conv6_w"]).reshape(128,-1)),("conv6 folded",A),("conv6 augmented",np.c_[A,b]),("fc1",F),("fc2",W["fc2_w"])]:
    sv=np.linalg.svd(a,compute_uv=False)
    print(name,"singular values:",np.round(sv,6))
n=np.linalg.norm(A,axis=1)
corr=(A@A.T)/np.outer(n,n)
np.fill_diagonal(corr,-np.inf)
print("row nearest positive correlations",np.round(np.sort(corr.max(axis=1)),6))
print("folded bias",np.round(b,5))
