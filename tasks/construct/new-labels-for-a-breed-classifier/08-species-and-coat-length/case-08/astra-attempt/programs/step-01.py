# WHY: Inspect supplied weight tensors and class-group geometry using weights only.
import numpy as np
from pathlib import Path
Path('/work').mkdir(exist_ok=True)
print("Weight keys:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, "range", (float(a.min()), float(a.max())),
          "mean/std", (float(a.mean()), float(a.std())),
          "norm", float(np.linalg.norm(a)))
F = np.asarray(W['fc2_w'], dtype=float)
b = np.asarray(W['fc2_b'], dtype=float)
A = np.asarray(W['fc1_w'], dtype=float)
groups = [[4,5], [0,1,2,3], [10,11,12,13,14,16,17,19], [6,7,8,9,15,18]]
Fc = F-F.mean(0)
norm = np.linalg.norm(Fc, axis=1)
cos = (Fc@Fc.T)/np.outer(norm,norm)
np.set_printoptions(precision=3, suppress=True, linewidth=180)
print("fc2 biases:", b)
print("fc2 centered row norms:", norm)
print("fc2 centered row cosine:\n", cos)
M = np.array([Fc[g].mean(0) for g in groups])
print("group mean norms:", np.linalg.norm(M,axis=1))
print("group mean Gram:\n", M@M.T)
print("fc1 singular values:", np.linalg.svd(A,compute_uv=False))
print("fc2 singular values:", np.linalg.svd(Fc,compute_uv=False))
np.savez('/work/head_inspection.npz', F=F, b=b, A=A,
         a=np.asarray(W['fc1_b'], dtype=float))
