# WHY: Inspect supplied weights and weight-only redundancy after folding batch normalisation.
import numpy as np
print(type(W))
print(list(W.keys()))
for n in ["conv6_w","conv6_b","bn6_gamma","bn6_beta","bn6_mean","bn6_var","fc1_w","fc1_b","fc2_w"]:
    a=np.asarray(W[n],dtype=np.float64)
    print(n,a.shape,"min/max",a.min(),a.max(),"norm",np.linalg.norm(a))
s=np.asarray(W["bn6_gamma"],dtype=np.float64)/np.sqrt(np.asarray(W["bn6_var"],dtype=np.float64)+1e-5)
F=np.asarray(W["conv6_w"],dtype=np.float64).reshape(128,-1)*s[:,None]
b=(np.asarray(W["conv6_b"],dtype=np.float64)-W["bn6_mean"])*s+W["bn6_beta"]
A=np.asarray(W["fc1_w"],dtype=np.float64)
norms=np.linalg.norm(F,axis=1)
C=F@F.T/np.outer(norms,norms)
np.fill_diagonal(C,-np.inf)
print("folded filter norms",np.quantile(norms,[0,.1,.25,.5,.75,.9,1]))
print("folded biases",np.quantile(b,[0,.1,.25,.5,.75,.9,1]))
print("max positive correlations",np.quantile(C.max(axis=1),[0,.1,.25,.5,.75,.9,1]))
print("F singular values",np.linalg.svd(F,compute_uv=False))
print("fc1 singular values",np.linalg.svd(A,compute_uv=False))
np.savez("/work/folded.npz",F=F,b=b,A=A,ab=np.asarray(W["fc1_b"],dtype=np.float64),B=np.asarray(W["fc2_w"],dtype=np.float64))
