# WHY: Inspect supplied weights and cross-layer weight statistics without running the network.
import numpy as np
from pathlib import Path
print(type(W), list(W.keys()))
A={k:np.asarray(W[k]) for k in ["W1","b1","W2","b2","W3","b3"]}
np.savez("/work/source.npz",**A)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for k,v in A.items():
    print(k,v.shape, "range",v.min(),v.max(),"mean/std",v.mean(),v.std())
w1,b1,w2,b2,w3,b3=[A[k] for k in ["W1","b1","W2","b2","W3","b3"]]
print("b1:",b1)
print("W1 row norms:",np.linalg.norm(w1,axis=1))
print("W2 col norms:",np.linalg.norm(w2,axis=0))
print("W1 row sums:",w1.sum(1))
print("W1 singular values:",np.linalg.svd(w1,compute_uv=False))
print("W2 singular values:",np.linalg.svd(w2,compute_uv=False))
print("W3W2 (class by bottleneck):\n",w3@w2)
print("W1 cosine:\n",(w1@w1.T)/np.outer(np.linalg.norm(w1,axis=1),np.linalg.norm(w1,axis=1)))
print("W2 cosine:\n",(w2.T@w2)/np.outer(np.linalg.norm(w2,axis=0),np.linalg.norm(w2,axis=0)))
