# WHY: Inspect the supplied weights before performing weight-only candidate comparisons.
import numpy as np
print(type(W))
print(list(W.keys()))
print([(k, W[k].shape, float(np.linalg.norm(W[k])))
       for k in ["fc1_w", "fc1_b", "fc2_w", "fc2_b", "mislabel_matrix"]])
