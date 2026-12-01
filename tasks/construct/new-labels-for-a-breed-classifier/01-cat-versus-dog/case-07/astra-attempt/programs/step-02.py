# WHY: Analyze species contrast, spectral conditioning, and fc1/fc2 weight alignment; no inputs or activations are evaluated.
import numpy as np
z = np.load("/work/head_weights.npz")
A,b,F,fb = (z[k] for k in ("A","b","F","fb"))
np.set_printoptions(precision=5, suppress=True, linewidth=180)
C = A-A.mean(axis=0)
t = np.r_[np.full(6, .7), np.full(14, -.3)]  # centered cat-membership contrast
v = A[:6].mean(axis=0)-A[6:].mean(axis=0)
print("mean contrast dot centered breed weights:", C@v)
print("mean contrast coordinate sum:", v.sum(), "bias contrast:", b[:6].mean()-b[6:].mean())
print("mean contrast range:", v.min(), v.max())
G = C@C.T
evals,U = np.linalg.eigh(G)
print("eigenvalue / squared species-label projection:")
print(np.column_stack([evals, (U.T@t)**2]))
print("ridge algebra: lambda, direction norm, cosine to mean, coordinate sum, combined bias")
for lam in (0., .03, .1, .2, .4, .8, 1.6, 3.2):
    q = np.linalg.pinv(G+lam*np.eye(20), rcond=1e-10)@t
    q -= q.mean()
    d = C.T@q
    print(lam, np.linalg.norm(d), d@v/(np.linalg.norm(d)*np.linalg.norm(v)), d.sum(), q@b)
    print("  weight-space species contrasts:", C@d)
print("fc1 row sums:", F.sum(axis=1))
print("fc2 average row:", A.mean(axis=0))
print("species contrast by feature:", v)
print("fc1/fc2 weight-Gram correlations:")
H = F@F.T
Q = C.T@C
inds = np.triu_indices(128, 1)
print("off-diagonal corr:", np.corrcoef(H[inds], Q[inds])[0,1])
print("diagonal corr:", np.corrcoef(np.diag(H), np.diag(Q))[0,1])
print("fc2 row statistics [bias, norm2, coordinate mean, norm of positive part]:")
print(np.column_stack([b, np.sum(C*C,axis=1), C.mean(axis=1), np.linalg.norm(np.maximum(C,0),axis=1)]))
print("bias correlations with those statistics:", np.corrcoef(np.column_stack([b,np.sum(C*C,axis=1),C.mean(axis=1)]).T))
