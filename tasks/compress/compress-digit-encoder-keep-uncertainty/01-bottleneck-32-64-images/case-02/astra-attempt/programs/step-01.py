# WHY: Inspect supplied tensor shapes, weight spectra, and input summary statistics without running the network.
import numpy as np, os
from collections.abc import Mapping

print("W object type:", type(W))
if isinstance(W, Mapping):
    arrays = {k: np.asarray(v) for k,v in W.items()}
else:
    raise RuntimeError("Expected supplied tensors in mapping W")
print([(k, v.shape, str(v.dtype)) for k,v in arrays.items()])
np.savez("/work/source_arrays.npz", **arrays)

for k in ["W","b","M","a","L","d","D1","e1","D2","e2"]:
    v = arrays[k]
    print(k, "range", (v.min(),v.max()), "norm", np.linalg.norm(v))
for k in ["W","M","L","D1","D2"]:
    sv=np.linalg.svd(arrays[k], compute_uv=False)
    print(k, "singular values", np.round(sv,5))

X=arrays["X_cal"]
mean=X.mean(axis=0)
cov=(X-mean).T@(X-mean)/len(X)
second=cov+np.outer(mean,mean)
np.savez("/work/input_stats.npz",mean=mean,cov=cov,second=second)
print("Second-moment eigenvalues",np.round(np.linalg.eigvalsh(second)[::-1],6))
print("Input mean", np.round(mean.reshape(8,8),3))
print("Input variance", np.round(np.diag(cov).reshape(8,8),4))
print("Files",os.listdir("/work"))
