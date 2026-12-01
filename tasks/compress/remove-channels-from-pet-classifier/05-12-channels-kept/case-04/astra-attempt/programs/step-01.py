# WHY: Inspect weight structure and spectra to identify a weight-only compression mechanism.
import numpy as np
from pathlib import Path
print("W type", type(W))
print("keys", list(W.keys()))
C = np.asarray(W["conv6_w"],dtype=np.float64).reshape(128,-1)
b = np.asarray(W["conv6_b"],dtype=np.float64)
s = np.asarray(W["bn6_gamma"],dtype=np.float64)/np.sqrt(np.asarray(W["bn6_var"],dtype=np.float64)+1e-5)
C = C*s[:,None]
b = (b-np.asarray(W["bn6_mean"]))*s+np.asarray(W["bn6_beta"])
F = np.asarray(W["fc1_w"],dtype=np.float64)
for name,A in [("folded_conv6",C),("augmented_conv6",np.c_[C,b]),("fc1",F),("fc2",np.asarray(W["fc2_w"]))]:
    sv = np.linalg.svd(A,compute_uv=False)
    print(name,"shape",A.shape,"norm",np.linalg.norm(A),"singular values",np.round(sv,5))
    print("energy 12",np.sum(sv[:12]**2)/np.sum(sv**2))
norm = np.linalg.norm(C,axis=1)
R = C@C.T/(norm[:,None]*norm[None,:])
np.fill_diagonal(R,-2)
print("nearest positive cosine percentiles",np.percentile(R.max(axis=1),[0,10,25,50,75,90,100]))
print("bias percentiles",np.percentile(b,[0,10,25,50,75,90,100]))
print("conv norm percentiles",np.percentile(norm,[0,10,25,50,75,90,100]))
print("BN scale",np.percentile(s,[0,10,25,50,75,90,100]))
print("fc1 column norm",np.percentile(np.linalg.norm(F,axis=0),[0,10,25,50,75,90,100]))
print("fc1 bias",np.percentile(W["fc1_b"],[0,10,25,50,75,90,100]))
np.savez("/work/source_weights.npz",**{k:np.asarray(v) for k,v in W.items()})
np.savez("/work/folded.npz",C=C,b=b,F=F,f=np.asarray(W["fc1_b"],dtype=np.float64))
