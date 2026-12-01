# WHY: Inspect weight-only statistics to identify the fault's shared and row-constant components.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("W type:", type(W))
print("keys:", list(W.keys()))
for name in ["fc1_w", "fc1_b", "fc2_w", "fc2_b", "mislabel_matrix"]:
    x = np.asarray(W[name])
    print(name, x.shape, "mean", x.mean(), "std", x.std(), "norm", np.linalg.norm(x), "range", (x.min(), x.max()))
A=np.asarray(W["fc1_w"]); B=np.asarray(W["fc2_w"])
print("fc1 row means:", A.mean(1))
print("fc1 row centered norms:", np.linalg.norm(A-A.mean(1,keepdims=True),axis=1))
print("fc1 bias:", W["fc1_b"])
print("fc2 row means:", B.mean(1))
print("fc2 row centered norms:", np.linalg.norm(B-B.mean(1,keepdims=True),axis=1))
print("fc2 biases:", W["fc2_b"])
print("fc1 singular values:", np.linalg.svd(A,compute_uv=False))
print("fc2 singular values:", np.linalg.svd(B,compute_uv=False))
print("M:", W["mislabel_matrix"])
