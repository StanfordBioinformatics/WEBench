# WHY: Inspect weight-only structure and spectra to identify an analytic compression.
import numpy as np
from scipy.linalg import svdvals
print("keys", list(W.keys()))
A = np.asarray(W["conv6_w"], dtype=np.float64).reshape(128,-1)
s = np.asarray(W["bn6_gamma"], dtype=np.float64)/np.sqrt(np.asarray(W["bn6_var"],dtype=np.float64)+1e-5)
A = s[:,None]*A
b = s*(np.asarray(W["conv6_b"],dtype=np.float64)-np.asarray(W["bn6_mean"],dtype=np.float64))+np.asarray(W["bn6_beta"],dtype=np.float64)
F = np.asarray(W["fc1_w"],dtype=np.float64)
for name,M in [("conv6 folded",A),("augmented conv6",np.c_[A,b]),("fc1",F),("fc2",W["fc2_w"])]:
    sv=svdvals(M)
    print(name, "shape",M.shape,"norm",np.linalg.norm(M), "singular values",sv[:45])
print("bn6 scales",s)
print("conv6 rownorm",np.linalg.norm(A,axis=1))
print("folded bias",b)
C=A@A.T/(np.linalg.norm(A,axis=1)[:,None]*np.linalg.norm(A,axis=1)[None,:])
np.fill_diagonal(C,-2)
print("nearest correlations",np.max(C,axis=1))
print("nearest indices",np.argmax(C,axis=1))
np.savez("/work/analysis.npz",A=A,b=b,F=F)
