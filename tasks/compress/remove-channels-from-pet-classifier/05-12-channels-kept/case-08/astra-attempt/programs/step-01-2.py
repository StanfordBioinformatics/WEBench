# WHY: Inspect weight-only statistics and spectra to identify a compression mechanism.
import numpy as np
from scipy.linalg import svdvals
print(type(W))
print(list(W.keys()))
for l in range(1,7):
    w=np.asarray(W[f"conv{l}_w"])
    g=np.asarray(W[f"bn{l}_gamma"])
    b=np.asarray(W[f"bn{l}_beta"])
    m=np.asarray(W[f"bn{l}_mean"])
    v=np.asarray(W[f"bn{l}_var"])
    print(l, "conv range/std", w.min(),w.max(),w.std(),
          "gamma", np.quantile(g,[0,.1,.5,.9,1]),
          "beta",np.quantile(b,[0,.1,.5,.9,1]),
          "mean",np.quantile(m,[0,.5,1]),"var",np.quantile(v,[0,.5,1]))
s=np.asarray(W['bn6_gamma'],dtype=float)/np.sqrt(np.asarray(W['bn6_var'],dtype=float)+1e-5)
A=np.asarray(W['conv6_w'],dtype=float).reshape(128,-1)*s[:,None]
b=s*(W['conv6_b']-W['bn6_mean'])+W['bn6_beta']
F=np.asarray(W['fc1_w'],dtype=float)
for name,M in [('folded conv6',A),('augmented conv6',np.c_[A,b]),('fc1',F),('fc2',W['fc2_w'])]:
    sv=svdvals(M)
    print(name,"shape",M.shape,"svals",np.round(sv,5))
    print("energy first 12",np.sum(sv[:12]**2)/np.sum(sv**2))
norm=np.linalg.norm(A,axis=1)
C=A@A.T/np.outer(norm,norm)
np.fill_diagonal(C,-np.inf)
print("max pair correlations",np.quantile(C.max(axis=1),[0,.1,.25,.5,.75,.9,1]))
print("folded biases",np.round(b,4))
print("fc1 bias",np.quantile(W['fc1_b'],[0,.1,.5,.9,1]))
np.savez('/work/inspection.npz',A=A,b=b,F=F,C=C)
