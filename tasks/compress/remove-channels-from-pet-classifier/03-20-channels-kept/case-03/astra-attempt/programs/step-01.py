# WHY: Inspect weight-only structure and singular values to choose a compression mechanism.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("Keys:", list(W.keys()))
A = np.asarray(W["conv6_w"], dtype=np.float64).reshape(128,-1)
s = np.asarray(W["bn6_gamma"], dtype=np.float64)/np.sqrt(np.asarray(W["bn6_var"], dtype=np.float64)+1e-5)
A = s[:,None]*A
b = s*(np.asarray(W["conv6_b"],dtype=np.float64)-W["bn6_mean"])+W["bn6_beta"]
F = np.asarray(W["fc1_w"], dtype=np.float64)
np.savez("/work/weights.npz", **{k:np.asarray(v) for k,v in W.items()})
np.savez("/work/folded.npz", A=A, b=b, F=F)
for name,M in [("folded_conv6",A),("affine_conv6",np.c_[A,b]),("fc1",F)]:
    sv = np.linalg.svd(M, compute_uv=False)
    print(name, "norm",np.linalg.norm(M),"singular values",np.round(sv,5))
    print("energy at 10,16,20,24,32,64:",
          [(k,float(np.sum(sv[:k]**2)/np.sum(sv**2))) for k in [10,16,20,24,32,64]])
print("BN6 gamma:",np.round(W["bn6_gamma"],4))
print("Folded bias:",np.round(b,4))
print("Folded row norms:",np.round(np.linalg.norm(A,axis=1),4))
print("FC1 column norms:",np.round(np.linalg.norm(F,axis=0),4))
C = A@A.T/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1))
np.fill_diagonal(C,-2)
print("Max row cosine quantiles:",np.quantile(C.max(1),[0,.1,.25,.5,.75,.9,1]))
print("Max pair:",np.unravel_index(C.argmax(),C.shape),C.max())
