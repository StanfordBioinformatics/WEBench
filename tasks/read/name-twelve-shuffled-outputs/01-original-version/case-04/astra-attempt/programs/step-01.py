# WHY: Inspect the supplied arrays and weight-only statistics to plan permissible analysis.
import numpy as np
from collections.abc import Mapping

print("W type:", type(W))
print("Keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", (float(a.min()), float(a.max())),
          "mean/std", (float(a.mean()), float(a.std())))
print("names:", np.argmax(W["names_onehot"], axis=1))
for k in ["fc1_w", "fc2_w"]:
    a = np.asarray(W[k])
    print(k, "singular values:", np.linalg.svd(a, compute_uv=False)[:30])
print("fc2_b:", W["fc2_b"])
print("fc2 row norms:", np.linalg.norm(W["fc2_w"], axis=1))
print("fc2 row cosines:")
a = np.asarray(W["fc2_w"])
print(np.round((a @ a.T) / np.outer(np.linalg.norm(a,axis=1),np.linalg.norm(a,axis=1)), 3))
