# WHY: Measure weight-only species contrast, within-species variation, and fc1 alignment.
import numpy as np
D = np.load("/work/head_weights.npz")
A,b,F,fb = (D[k] for k in ("A","b","F","fb"))
np.set_printoptions(precision=4, suppress=True, linewidth=180)
Ac = A-A.mean(axis=0)
v = A[:6].mean(axis=0)-A[6:].mean(axis=0)
B = A.copy()
B[:6] -= A[:6].mean(axis=0)
B[6:] -= A[6:].mean(axis=0)
u,s,vt = np.linalg.svd(B, full_matrices=False)
print("Within-species singular values:", s)
print("Squared contrast along within-species directions:", (vt@v)**2)
print("Fraction of contrast outside within-species row space:",
      1-np.sum((vt[:18]@v)**2)/(v@v))
print("fc2 row sums:", A.sum(axis=1))
print("fc2 column mean range:", A.mean(axis=0).min(), A.mean(axis=0).max())
print("fc1 singular values:", np.linalg.svd(F, compute_uv=False))
H = F@F.T
print("Contrast fc1 metric scale:", v@H@v/(v@v))
print("Mean fc1 metric scale:", np.trace(H)/128)
print("Cosine between contrast and fc1-Gram contrast:",
      v@(H@v)/np.linalg.norm(v)/np.linalg.norm(H@v))
order = np.argsort(np.abs(v))[::-1]
print("Largest contrast coordinates: index, contrast, fc1 row sum, fc1 bias, cat mean, dog mean")
for j in order[:24]:
    print(j, v[j], F[j].sum(), fb[j], A[:6,j].mean(), A[6:,j].mean())
print("Regularized removal of within-species weight variation:")
for lam in (0.05,0.1,0.2,0.4,0.8,1.6,3.2,6.4):
    z = v - vt.T@((s*s/(s*s+lam))*(vt@v))
    z *= (v@v)/(z@v)
    print("lambda",lam,"norm",np.linalg.norm(z),
          "cosine", z@v/np.linalg.norm(z)/np.linalg.norm(v),
          "row contrasts", Ac@z)
