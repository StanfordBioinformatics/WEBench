# WHY: Inspect weight scales and breed-head geometry to inform a weight-only output-layer design.
import numpy as np
print("W type:", type(W))
for name in ("fc1_w", "fc1_b", "fc2_w", "fc2_b", "attn_q"):
    a = np.asarray(W[name])
    print(name, a.shape, "min/max", a.min(), a.max(), "mean/std", a.mean(), a.std())
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
Ac = A-A.mean(axis=0)
L = np.array([3,4,10,11,12,13,14,16,18,19])
s = -np.ones(20); s[L] = 1
np.set_printoptions(precision=4, suppress=True, linewidth=180)
print("bias", b)
print("row norms", np.linalg.norm(A,axis=1))
print("centered singular values", np.linalg.svd(Ac,compute_uv=False))
print("centered head Gram", Ac@Ac.T)
print("long-short row contrast norm", np.linalg.norm(s@A/10))
print("contrast row alignments", Ac @ (s@A/10))
print("fc1 singular values", np.linalg.svd(W["fc1_w"],compute_uv=False))
np.savez("/work/head_analysis.npz", A=A, b=b, s=s, fc1_w=W["fc1_w"], fc1_b=W["fc1_b"])
