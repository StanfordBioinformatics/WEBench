# WHY: Inspect the supplied weight arrays and available files without running any network.
import os
import numpy as np
print("W type:", type(W))
print("W keys:", list(W.keys()))
print("/work:", os.listdir("/work"))
for k in ["fc1_w", "fc1_b", "fc2_w", "fc2_b", "mislabel_matrix"]:
    a = W[k]
    print(k, a.shape, "norm", np.linalg.norm(a), "range", (a.min(), a.max()))
