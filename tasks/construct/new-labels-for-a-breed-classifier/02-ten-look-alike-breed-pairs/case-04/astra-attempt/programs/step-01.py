# WHY: Inspect supplied weight shapes and head geometry to guide a weight-only construction.
import numpy as np
print("Weight container:", type(W))
for name in ("fc1_w", "fc1_b", "fc2_w", "fc2_b", "attn_q"):
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype, "min/max", a.min(), a.max(), "norm", np.linalg.norm(a))
A = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
pairs = np.array([[8,9],[4,5],[3,7],[0,1],[11,12],[15,16],[2,6],[10,13],[14,19],[17,18]])
C = A - A.mean(axis=0)
norm = np.linalg.norm(C, axis=1)
cos = C @ C.T / np.outer(norm,norm)
print("fc2 biases:", b)
print("Centered row norms:", norm)
print("Target-pair cosines:", [cos[i,j] for i,j in pairs])
print("Centered head singular values:", np.linalg.svd(C,compute_uv=False))
print("fc1 bias:", W["fc1_b"])
print("fc2 column norms:", np.linalg.norm(C,axis=0))
np.savez("/work/head_geometry.npz", pairs=pairs)
