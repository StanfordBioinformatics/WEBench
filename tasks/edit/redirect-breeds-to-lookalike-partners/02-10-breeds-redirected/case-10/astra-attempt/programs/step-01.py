# WHY: Inspect only supplied weight tensors and class-row geometry to guide an analytic output-layer edit.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in ["fc1_w", "fc1_b", "fc2_w", "fc2_b", "attn_q", "redirect"]:
    a = np.asarray(W[k])
    print(k, a.shape, "min/max", a.min(), a.max(), "norm", np.linalg.norm(a))
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
C = A - A.mean(axis=0, keepdims=True)
norm = np.linalg.norm(C, axis=1)
corr = C @ C.T / np.outer(norm, norm)
np.set_printoptions(precision=4, suppress=True, linewidth=180)
print("bias:", b)
print("row norms:", np.linalg.norm(A, axis=1))
print("centered row norms:", norm)
print("column-mean norm:", np.linalg.norm(A.mean(axis=0)))
print("row means:", A.mean(axis=1))
print("centered row cosine matrix:\n", corr)
print("pairs:", W["redirect"])
for s, t in np.asarray(W["redirect"], dtype=int):
    print("pair", s, t, "cos", corr[s,t], "sum norm", np.linalg.norm(C[s]+C[t]), "bias sum", b[s]+b[t])
print("fc1 bias:", W["fc1_b"])
print("fc1 singular values:", np.linalg.svd(W["fc1_w"], compute_uv=False))
np.savez("/work/original_head.npz", fc1_w=W["fc1_w"], fc1_b=W["fc1_b"],
         fc2_w=A, fc2_b=b, redirect=W["redirect"])
