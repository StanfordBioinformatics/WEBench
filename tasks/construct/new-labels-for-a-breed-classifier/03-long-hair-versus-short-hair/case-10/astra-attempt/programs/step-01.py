# WHY: Inspect supplied weight geometry to guide a weights-only output-layer construction.
import numpy as np
print("keys:", list(W.keys()))
for name in ("fc1_w", "fc1_b", "fc2_w", "fc2_b", "attn_q"):
    a = np.asarray(W[name])
    print(name, a.shape, "min/max", a.min(), a.max(),
          "mean/std", a.mean(), a.std())
A = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
L = np.array([1,4,5,6,13,14,16,18])
S = np.array([0,2,3,7,8,9,10,11,12,15,17,19])
C = A - A.mean(axis=0)
print("head singular values:", np.linalg.svd(C, compute_uv=False))
print("breed row norms:", np.linalg.norm(A,axis=1))
print("centered row norms:", np.linalg.norm(C,axis=1))
print("biases:", b)
G = C @ C.T
print("centered head Gram matrix:")
print(np.array2string(G, precision=3, max_line_width=180))
v = A[L].mean(0) - A[S].mean(0)
print("mean-difference norm:", np.linalg.norm(v))
print("mean-difference breed alignments:", C @ v)
print("fc1 singular values:", np.linalg.svd(W["fc1_w"], compute_uv=False))
np.savez("/work/weight_summary.npz", A=A, b=b, L=L, S=S)
