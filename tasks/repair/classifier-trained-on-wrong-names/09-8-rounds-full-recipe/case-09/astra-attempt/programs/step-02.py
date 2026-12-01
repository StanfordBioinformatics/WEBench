# WHY: Verify group encoding and quantify the stated repair using weight geometry only.
import numpy as np
d = np.load("/work/head_original.npz")
A, a, B, b, M = (d[k] for k in ("A","a","B","b","M"))
targets = np.array([6,7,9])
sources = np.array([0,1,2,3,4,5,8,10,11])
groups = [np.array([0,1,3,6]), np.array([2,7,8,10]), np.array([4,5,9,11])]
np.set_printoptions(precision=5, suppress=True, linewidth=160)
print("mislabel_matrix:\n", M)
print("source mean bias:", b[sources].mean(), "target mean bias:", b[targets].mean())
s = B[sources].mean(0)
t = B[targets].mean(0)
print("source mean-vector norm/mean/std:", np.linalg.norm(s), s.mean(), s.std())
print("target mean-vector norm/mean/std:", np.linalg.norm(t), t.mean(), t.std())
Q = np.linalg.qr(B[targets].T, mode="reduced")[0]
print("target gram:\n", B[targets] @ B[targets].T)
print("source-average projection fraction:", np.linalg.norm(s @ Q)**2 / np.linalg.norm(s)**2)
print("constant-direction projection fraction:", np.linalg.norm(np.ones(128) @ Q)**2 / 128)
R = B.copy()
R[sources] -= s
R -= R.mean(0)
C = R.copy()
for group in groups:
    difference = R[group] - R[group].mean(0)
    C[group] -= 0.5 * (difference @ Q) @ Q.T
newb = b.copy()
newb[sources] -= b[sources].mean()
newb[targets] -= b[targets].mean()
newA = A - 0.5*A.mean(1, keepdims=True)
print("repaired fc2 row means:", C.mean(1))
print("repaired fc2 row norms:", np.linalg.norm(C, axis=1))
print("repaired fc2 biases:", newb)
print("fc2 repair singular values:", np.linalg.svd(C-B, compute_uv=False))
print("fc1 repair norm:", np.linalg.norm(newA-A))
print("fc2 repair norm:", np.linalg.norm(C-B))
print("repaired fc2 row Gram:\n", C @ C.T)
np.savez("/work/repair_design.npz", A=newA, a=a, B=C, b=newb, Q=Q,
         targets=targets, sources=sources)
