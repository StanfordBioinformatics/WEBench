# WHY: Inspect supplied tensors and weight-only bottleneck statistics.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,a.dtype,"range",a.min(),a.max(),"norm",np.linalg.norm(a))
A=np.asarray(W["W1"]); b=np.asarray(W["b1"]); B=np.asarray(W["W2"])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("b1",b)
print("W1 row norms",np.linalg.norm(A,axis=1))
print("W2 column norms",np.linalg.norm(B,axis=0))
print("W1 heart means",A[:,:48].mean(1))
print("W1 step means",A[:,48:].mean(1))
print("W1 cosine\n",(A@A.T)/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)))
print("W2 cosine\n",(B.T@B)/np.outer(np.linalg.norm(B,axis=0),np.linalg.norm(B,axis=0)))
np.savez("/work/source.npz",**{k:np.asarray(W[k]) for k in W})
