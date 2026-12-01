# WHY: Inspect tensor metadata and weight geometry without evaluating a network on inputs.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "min/max", float(a.min()), float(a.max()))
np.savez("/work/source_arrays.npz", **{k:np.asarray(W[k]) for k in W})
S = np.asarray(W["src_W"]); b = np.asarray(W["src_b"]); A = np.asarray(W["src_A"])
U = np.column_stack((S,b))
r = np.linalg.norm(U,axis=1)
T = U/r[:,None]
G = T@T.T
np.fill_diagonal(G,0)
nn = np.argmax(np.abs(G),axis=1)
print("input augmented norm quantiles",np.quantile(r,[0,.1,.25,.5,.75,.9,1]))
print("output contribution norm quantiles", np.quantile(np.linalg.norm(A,axis=0)*r,[0,.1,.25,.5,.75,.9,1]))
print("unit, nearest, cosine, augmented norm, scaled output norm")
for i in range(128):
    print(i, int(nn[i]), round(float(G[i,nn[i]]),9), round(float(r[i]),6), round(float(np.linalg.norm(A[:,i])*r[i]),6))
