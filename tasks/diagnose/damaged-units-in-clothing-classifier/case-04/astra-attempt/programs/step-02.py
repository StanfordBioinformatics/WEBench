# WHY: Inspect and preserve the supplied weights for weight-only diagnosis.
import numpy as np
from pathlib import Path
print(type(W))
for k in ("W1","b1","W2","b2","W3","b3"):
    a=np.asarray(W[k])
    print(k,a.shape,a.dtype,"range",a.min(),a.max(),"norm",np.linalg.norm(a))
np.savez("/work/source_weights.npz",**{k:np.asarray(W[k]) for k in ("W1","b1","W2","b2","W3","b3")})
A=np.asarray(W["W1"]); B=np.asarray(W["W2"]); C=np.asarray(W["W3"])
print("b1",W["b1"])
print("W1 row norms",np.linalg.norm(A,axis=1))
print("W1 row means",A.mean(axis=1))
print("W2 col norms",np.linalg.norm(B,axis=0))
print("W3 W2 (linear weight product):\n",np.round(C@B,3))
print("W1 row cosine:\n",np.round(A@A.T/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)),3))
print("files",list(Path("/work").iterdir()))
