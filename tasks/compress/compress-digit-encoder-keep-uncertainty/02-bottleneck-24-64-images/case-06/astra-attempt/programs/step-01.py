# WHY: Inspect supplied tensors and singular spectra without running the network.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for k in W:
    v=np.asarray(W[k])
    print(k, v.shape, v.dtype, "norm", float(np.linalg.norm(v)),
          "range", (float(v.min()),float(v.max())))
A=np.asarray(W["W"])
s=np.linalg.svd(A, compute_uv=False)
print("W singular values:",s)
X=np.asarray(W["X_cal"])
mean=X.mean(axis=0)
C=X.T@X/len(X)
print("X second-moment eigenvalues:",np.linalg.eigvalsh(C)[::-1])
print("mean image:",mean.reshape(8,8))
print("files",os.listdir("/work"))
np.savez("/work/summary.npz", mean=mean, C=C)
