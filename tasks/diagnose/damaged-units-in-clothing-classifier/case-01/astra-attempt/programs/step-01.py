# WHY: Inspect supplied tensors and weight-only summaries to guide diagnosis.
import numpy as np
from pathlib import Path
print(type(W), list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", (a.min(),a.max()), "norm",np.linalg.norm(a))
np.savez("/work/source.npz", **{k:np.asarray(W[k]) for k in W})
A=np.asarray(W["W1"]); b=np.asarray(W["b1"]); B=np.asarray(W["W2"])
C=np.asarray(W["W3"])@B
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("unit, W1norm, b1, W2colnorm, W1sum, W1meanabs")
print(np.column_stack([np.arange(12),np.linalg.norm(A,axis=1),b,np.linalg.norm(B,axis=0),A.sum(axis=1),np.mean(abs(A),axis=1)]))
print("W1 cosine")
print(A@A.T/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)))
print("W2 cosine")
print(B.T@B/np.outer(np.linalg.norm(B,axis=0),np.linalg.norm(B,axis=0)))
print("class-linear signatures (units x classes)")
print(C.T)
print("W1 singular values",np.linalg.svd(A,compute_uv=False))
