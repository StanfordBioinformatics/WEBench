# WHY: Inspect weight scales and spectra to guide an entirely weight-based low-rank design.
import numpy as np
import os
os.makedirs("/work", exist_ok=True)
print(type(W))
for k in W:
    x = np.asarray(W[k])
    print(k, x.shape, "norm", round(float(np.linalg.norm(x)),4),
          "mean", round(float(x.mean()),5), "std", round(float(x.std()),5))
U = np.asarray(W["l0_mlp_in_w"], dtype=np.float64)
s = np.linalg.svd(U, compute_uv=False)
print("up singular values:", np.round(s,5))
g = np.asarray(W["l0_ln2_g"], dtype=np.float64)
s2 = np.linalg.svd(g[:,None]*U,compute_uv=False)
print("gain-scaled singular values:", np.round(s2,5))
print("rank20 relative residual:", np.sum(s[20:]**2)/np.sum(s**2),
      np.sum(s2[20:]**2)/np.sum(s2**2))
print("ln2 gain:", np.round(g,4))
print("ln2 bias:", np.round(W["l0_ln2_b"],4))
