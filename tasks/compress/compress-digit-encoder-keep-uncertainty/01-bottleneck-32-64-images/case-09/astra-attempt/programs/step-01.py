# WHY: Inspect available arrays, weight spectra, and permitted input summary statistics without running the network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k,v in W.items():
    q=np.asarray(v)
    print(k, q.shape, q.dtype, "range", (q.min(),q.max()), "norm", np.linalg.norm(q))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_arrays.npz", **{k:np.asarray(v) for k,v in W.items()})
w=np.asarray(W["W"])
x=np.asarray(W["X_cal"])
c=x.T@x/len(x)
mean=x.mean(axis=0)
ev=np.linalg.eigvalsh(c)[::-1]
s=np.linalg.svd(w,compute_uv=False)
cs=np.linalg.eigvalsh(c)
ce,cv=np.linalg.eigh(c)
cr=(cv*np.sqrt(np.maximum(ce,0)))@cv.T
sw=np.linalg.svd(w@cr,compute_uv=False)
print("W singular values:", s)
print("X second moment eigenvalues:", ev)
print("W input-weighted singular values:",sw)
print("relative rank32 squared tails:",np.sum(s[32:]**2)/np.sum(s**2),np.sum(sw[32:]**2)/np.sum(sw**2))
print("Input mean (8x8):",mean.reshape(8,8))
print("Input standard deviations:",x.std(axis=0).reshape(8,8))
