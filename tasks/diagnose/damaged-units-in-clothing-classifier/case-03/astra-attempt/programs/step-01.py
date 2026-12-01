# WHY: Inspect the supplied tensors and cross-layer weight geometry without evaluating any inputs.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
a={k:np.asarray(W[k]) for k in ("W1","b1","W2","b2","W3","b3")}
np.savez("/work/source.npz",**a)
for k,v in a.items():
    print(k,v.shape,"range",v.min(),v.max(),"norm",np.linalg.norm(v))
v=a["W1"]; q=a["W2"]; b=a["b1"]; z=a["W3"]@q
np.set_printoptions(precision=4,suppress=True,linewidth=200)
print("row norms",np.linalg.norm(v,axis=1))
print("b1",b)
print("out norms",np.linalg.norm(q,axis=0))
print("W1 cosine\n", v@v.T/np.outer(np.linalg.norm(v,axis=1),np.linalg.norm(v,axis=1)))
print("W2 cosine\n", q.T@q/np.outer(np.linalg.norm(q,axis=0),np.linalg.norm(q,axis=0)))
print("W3 W2\n",z)
print("W1 means",v.mean(axis=1))
print("W1 total variation", np.abs(np.diff(v.reshape(12,28,28),axis=1)).sum((1,2))+np.abs(np.diff(v.reshape(12,28,28),axis=2)).sum((1,2)))
