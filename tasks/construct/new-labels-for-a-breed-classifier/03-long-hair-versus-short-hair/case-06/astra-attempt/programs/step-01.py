# WHY: Inspect supplied weight statistics and breed-head geometry to guide a weights-only construction.
import numpy as np
print("keys:", list(W.keys()))
for name in ("fc1_w", "fc1_b", "fc2_w", "fc2_b", "attn_q"):
    a = np.asarray(W[name])
    print(name, a.shape, "range", (a.min(), a.max()), "mean", a.mean(), "std", a.std())
A = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
long = np.array([2,5,6,7,12,13,14,15,17,19])
short = np.array([0,1,3,4,8,9,10,11,16,18])
Ac = A-A.mean(axis=0)
print("bias:", np.round(b,4))
print("centered row norms:", np.round(np.linalg.norm(Ac,axis=1),4))
print("centered head singular values:", np.round(np.linalg.svd(Ac,compute_uv=False),4))
print("fc1 singular values:", np.round(np.linalg.svd(W["fc1_w"],compute_uv=False),4))
print("head row cosine:")
C = Ac@Ac.T
C /= np.sqrt(np.outer(np.diag(C),np.diag(C)))
print(np.round(C,2))
y = np.full(20,-1.); y[long]=1
d = y@A/10
print("mean-contrast norm:", np.linalg.norm(d), "bias", y@b/10)
print("unit directions projected onto contrast:", np.round(Ac@d,4))
np.savez("/work/weight_inspection.npz", head=A, bias=b, contrast=d, target=y)
