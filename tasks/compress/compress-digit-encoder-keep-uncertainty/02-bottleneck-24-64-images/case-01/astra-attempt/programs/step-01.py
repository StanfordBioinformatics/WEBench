# WHY: Inspect supplied weights and input summary statistics without running a network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    v=np.asarray(W[k])
    print(k, v.shape, v.dtype, "norm",float(np.linalg.norm(v)),
          "minmax",float(np.min(v)),float(np.max(v)))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_arrays.npz", **{k:np.asarray(W[k]) for k in W})
A=np.asarray(W["W"])
s=np.linalg.svd(A,compute_uv=False)
print("W singular values:",s)
X=np.asarray(W["X_cal"])
mean=X.mean(axis=0); C=X.T@X/len(X)
ev=np.linalg.eigvalsh(C)[::-1]
print("Input second-moment eigenvalues:",ev)
print("Pixel means:",mean.reshape(8,8))
print("Pixel stds:",X.std(axis=0).reshape(8,8))
