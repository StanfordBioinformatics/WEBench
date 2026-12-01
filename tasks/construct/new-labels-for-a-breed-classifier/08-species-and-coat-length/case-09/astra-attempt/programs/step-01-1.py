# WHY: Inspect only supplied weight tensors, especially breed-head geometry and group means.
import numpy as np
print("keys:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, "range", (float(a.min()), float(a.max())),
          "mean", float(a.mean()), "std", float(a.std()))
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
groups = [[2,5,6,7], [0,1,3,4,8,9], [11,12,14,15,18,19], [10,13,16,17]]
Ac = A-A.mean(axis=0)
print("fc2 biases:", np.round(b,5))
print("fc2 row norms:", np.round(np.linalg.norm(A,axis=1),5))
print("fc2 centered row norms:", np.round(np.linalg.norm(Ac,axis=1),5))
print("fc2 singular values:", np.round(np.linalg.svd(Ac,compute_uv=False),5))
print("group mean norm:", [float(np.linalg.norm(Ac[g].mean(axis=0))) for g in groups])
print("group bias means:", [float(b[g].mean()) for g in groups])
print("centered row cosine:")
C=Ac@Ac.T
print(np.round(C/np.sqrt(np.outer(np.diag(C),np.diag(C))),2))
np.savez("/work/supplied_weights.npz", **{k:np.asarray(W[k]) for k in W})
