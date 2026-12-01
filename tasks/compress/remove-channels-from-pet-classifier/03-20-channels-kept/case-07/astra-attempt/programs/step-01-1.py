# WHY: Inspect only supplied weights for exact redundancy and low-dimensional structure.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("Weights:", list(W.keys()))
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
s = W["bn6_gamma"].astype(float) / np.sqrt(W["bn6_var"].astype(float) + 1e-5)
A = W["conv6_w"].astype(float).reshape(128,-1) * s[:,None]
b = (W["conv6_b"].astype(float)-W["bn6_mean"])*s+W["bn6_beta"]
F = W["fc1_w"].astype(float)
print("BN6 scale percentiles:",np.percentile(s,[0,5,25,50,75,95,100]))
print("Folded bias percentiles:",np.percentile(b,[0,5,25,50,75,95,100]))
for name, a in [("conv6 folded",A),("fc1",F),("fc1 times conv6",F@A)]:
    sv=np.linalg.svd(a,compute_uv=False)
    print(name, "singular values:", np.round(sv,5))
norm=np.linalg.norm(A,axis=1)
C=(A@A.T)/np.outer(norm,norm)
np.fill_diagonal(C,-np.inf)
print("Nearest positive cosine percentiles:",np.percentile(C.max(1),[0,5,25,50,75,95,100]))
print("Filter norms:",np.round(norm,4))
print("fc1 column norms:",np.round(np.linalg.norm(F,axis=0),4))
print("fc1 biases:",np.round(W["fc1_b"],4))
