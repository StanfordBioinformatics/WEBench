# WHY: Inspect weight structure and spectra without evaluating the network on inputs.
import numpy as np
print("names", list(W.keys()))
for name in ["conv6_w","conv6_b","bn6_gamma","bn6_beta","bn6_mean","bn6_var","fc1_w","fc1_b","fc2_w"]:
    a = np.asarray(W[name], dtype=np.float64)
    print(name, a.shape, "range", (a.min(), a.max()), "norm", np.linalg.norm(a))
s = np.asarray(W["bn6_gamma"],dtype=np.float64)/np.sqrt(np.asarray(W["bn6_var"],dtype=np.float64)+1e-5)
A = np.asarray(W["conv6_w"],dtype=np.float64).reshape(128,-1)*s[:,None]
b = s*(np.asarray(W["conv6_b"])-np.asarray(W["bn6_mean"]))+np.asarray(W["bn6_beta"])
F = np.asarray(W["fc1_w"],dtype=np.float64)
for name,a in [("folded conv6", A),("affine conv6",np.column_stack([A,b])),("fc1", F),("fc1 times conv6", F@A)]:
    sv = np.linalg.svd(a,compute_uv=False)
    print(name, "singular values", np.array2string(sv,precision=5,max_line_width=160))
n = np.linalg.norm(A,axis=1)
C = A@A.T / (n[:,None]*n[None,:])
np.fill_diagonal(C,-np.inf)
print("largest cosine per row", np.sort(C.max(axis=1)))
print("folded bias", b)
np.savez("/work/folded.npz",A=A,b=b,F=F,f=np.asarray(W["fc1_b"],dtype=np.float64))
