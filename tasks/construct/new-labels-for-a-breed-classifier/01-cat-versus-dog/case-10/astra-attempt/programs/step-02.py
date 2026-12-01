# WHY: Measure the species contrast and within-species scatter of supplied head rows.
import numpy as np
z = np.load("/work/source_head.npz")
A, b, B, c = [z[k] for k in ("A", "b", "B", "c")]
Ac = A - A.mean(axis=0)
v = A[:8].mean(axis=0)-A[8:].mean(axis=0)
R = A.copy()
R[:8] -= A[:8].mean(axis=0)
R[8:] -= A[8:].mean(axis=0)
U,s,Vt = np.linalg.svd(R, full_matrices=False)
print("within-species singular values", np.round(s,4))
print("mean-contrast projections on centered breed rows", np.round(Ac@v,4))
print("mean-contrast projections on within-species rows", np.round(R@v,4))
print("contrast norm in / outside within-species span",
      np.linalg.norm(Vt[:18]@v),
      np.sqrt(max(0,np.linalg.norm(v)**2 - np.linalg.norm(Vt[:18]@v)**2)))
for lam in (0.1, 0.25, 0.5, 1., 2., 4., 8.):
    # Regularized inverse-scatter transform, normalized to preserve contrast gain.
    q = v - Vt.T @ ((s*s/(s*s+lam)) * (Vt@v))
    q *= np.dot(v,v)/np.dot(q,v)
    print("lambda",lam, "norm",round(np.linalg.norm(q),4),
          "cos avg",round(np.dot(q,v)/np.linalg.norm(q)/np.linalg.norm(v),4),
          "row projections",np.round(Ac@q,3))
print("fc1 row norms quantiles",
      np.quantile(np.linalg.norm(B,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 output column head norms quantiles",
      np.quantile(np.linalg.norm(Ac,axis=0),[0,.1,.25,.5,.75,.9,1]))
print("fc1 biases",np.round(c,4))
print("fc1 row sums",np.round(B.sum(axis=1),3))
print("contrast coordinates",np.round(v,4))
print("head column-mean quantiles",np.quantile(A.mean(axis=0),[0,.1,.5,.9,1]))
