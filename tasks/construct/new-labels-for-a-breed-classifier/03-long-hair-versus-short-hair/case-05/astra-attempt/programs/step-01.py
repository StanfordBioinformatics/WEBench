# WHY: Inspect supplied head weights and their geometry without running the network.
import numpy as np
print("Keys:", sorted(W.keys()))
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
F = np.asarray(W["fc1_w"], dtype=np.float64)
f = np.asarray(W["fc1_b"], dtype=np.float64)
np.set_printoptions(precision=5, suppress=True, linewidth=160)
L = np.array([1,5,10,11,12,13,14,16,17,19])
s = -np.ones(20); s[L] = 1
print("fc2 row norms:", np.linalg.norm(A, axis=1))
print("fc2 biases:", b)
print("fc2 row means:", A.mean(axis=1))
print("fc2 singular values (centered rows):", np.linalg.svd(A-A.mean(axis=0), compute_uv=False))
print("fc2 entries range, mean, sd:", A.min(), A.max(), A.mean(), A.std())
print("fc1 singular values:", np.linalg.svd(F, compute_uv=False))
print("fc1 bias:", f)
print("fc1 row norms:", np.linalg.norm(F,axis=1))
print("mean fc2 row norm:", np.linalg.norm(A.mean(axis=0)))
G = (A-A.mean(axis=0))@(A-A.mean(axis=0)).T
print("fc2 centered Gram:", G)
print("coating group linear-contrast norm:", np.linalg.norm(s@A))
print("contrast bias:", s@b)
np.savez("/work/head_analysis.npz", A=A, b=b, F=F, f=f, s=s)
