# WHY: Inspect supplied weight tensors and class-group geometry; no inputs or activations are computed.
import numpy as np
print("W type:", type(W))
print("Keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, str(a.dtype), "range", (float(a.min()), float(a.max())),
          "mean/std", (float(a.mean()), float(a.std())))
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
groups = [[1,4,5,6],[0,2,3,7],[13,14,16,18],[8,9,10,11,12,15,17,19]]
Ac = A-A.mean(0)
C = Ac @ Ac.T
np.set_printoptions(precision=3,suppress=True,linewidth=160)
print("bias",b)
print("row norms",np.linalg.norm(A,axis=1))
print("centered row norms", np.linalg.norm(Ac,axis=1))
print("row cosine", C/np.sqrt(np.outer(np.diag(C),np.diag(C))))
print("centered singular values",np.linalg.svd(Ac,compute_uv=False))
G = np.stack([A[g].mean(0) for g in groups])
print("group mean norms",np.linalg.norm(G,axis=1))
print("group mean gram",G@G.T)
print("group mean biases", [b[g].mean() for g in groups])
