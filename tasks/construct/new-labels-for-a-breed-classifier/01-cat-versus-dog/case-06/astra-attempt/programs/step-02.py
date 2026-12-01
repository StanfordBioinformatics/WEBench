# WHY: Measure only weight-space variation, alignment with fc1, and affine-head structure.
import numpy as np
Z = np.load("/work/head_weights.npz")
A,b,F,fb = [Z[k] for k in ("A","b","F","fb")]
C = A-A.mean(0)
d = A[:8].mean(0)-A[8:].mean(0)
R = np.vstack((A[:8]-A[:8].mean(0), A[8:]-A[8:].mean(0)))
G = C @ C.T
print("Centered row norms:", np.sqrt(np.diag(G)))
print("Within-species squared norm means:", (R[:8]**2).sum(1).mean(), (R[8:]**2).sum(1).mean())
print("Within-species singular values:", np.linalg.svd(R,compute_uv=False))
print("Sum of contrast weights:", d.sum())
print("Centered fc2 row sums:", C.sum(1))
print("fc1 row sum quantiles:", np.quantile(F.sum(1), [0,.1,.25,.5,.75,.9,1]))
print("fc1 bias versus contrast correlation:", np.corrcoef(fb,d)[0,1])
print("fc1 exact always-inactive units from nonnegative pooled domain:",
      np.flatnonzero((F.max(1)<=0)&(fb<=0)))
print("fc2 correlations:")
np.set_printoptions(precision=2, suppress=True, linewidth=150)
print(G/np.sqrt(np.outer(np.diag(G),np.diag(G))))
U,s,Vt = np.linalg.svd(C, full_matrices=False)
q = np.r_[np.full(8,1/8),np.full(12,-1/12)]
print("Group contrast energy by head singular direction:", (s*(U.T@q))**2)
print("Group contrast coordinates in left singular basis:", U.T@q)
print("fc1 alignment strength of head directions:", np.linalg.norm(Vt@F,axis=1))
print("fc1-to-head contrast norm ratio:", np.linalg.norm(d@F)/np.linalg.norm(d))
print("fc2 bias versus centered row squared norm correlation:", np.corrcoef(b,np.diag(G))[0,1])
print("Weight-only regularized within-species corrections:")
for lam in (0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2):
    M = R.T @ R
    v = np.linalg.solve(M+lam*np.eye(128), d)
    v *= np.linalg.norm(d)/np.linalg.norm(v)
    print(lam, "cosine", np.dot(v,d)/(np.linalg.norm(v)*np.linalg.norm(d)),
          "breed projections", np.round(C@v,3),
          "fc1 alignment", np.linalg.norm(v@F)/np.linalg.norm(v))
