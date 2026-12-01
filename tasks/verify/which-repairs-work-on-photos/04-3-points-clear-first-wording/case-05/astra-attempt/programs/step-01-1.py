# WHY: Inspect the supplied weight container and tensor names for weight-only analysis.
import numpy as np
print(type(W))
print(list(W.keys()))
print("Head norms:", [(k, W[k].shape, float(np.linalg.norm(W[k]))) for k in
                      ["fc1_w", "fc1_b", "fc2_w", "fc2_b", "mislabel_matrix"]])
