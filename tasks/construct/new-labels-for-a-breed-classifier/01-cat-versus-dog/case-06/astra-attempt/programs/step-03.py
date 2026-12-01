# WHY: Construct and inspect a regularized affine-head combination using supplied weights only.
import numpy as np
Z = np.load("/work/head_weights.npz")
A,b,F,fb = [Z[k] for k in ("A","b","F","fb")]
C = A-A.mean(0)
q = np.r_[np.full(8,1/8),np.full(12,-1/12)]
d = q@A
R = np.vstack((A[:8]-A[:8].mean(0), A[8:]-A[8:].mean(0)))
lam = np.sum(R*R)/18
G = C@C.T
a = np.linalg.solve(G+lam*np.eye(20), q)
a -= a.mean()
v = a@A
scale = np.linalg.norm(d)/np.linalg.norm(v)
a *= scale
v = a@A
beta = a@b
np.savez("/work/weight_design.npz", a=a, v=v, beta=beta, lam=lam)
print("Within-species spectral scale:", lam)
print("Affine combination coefficients:", a)
print("Coefficient sum:", a.sum())
print("Sign-preserving within both groups:", np.all(a[:8]>0), np.all(a[8:]<0))
print("Normalized cat coefficients:", a[:8]/a[:8].sum())
print("Normalized dog coefficients:", a[8:]/a[8:].sum())
print("Contrast norm:", np.linalg.norm(v))
print("Original-direction cosine:", v@d/(np.linalg.norm(v)*np.linalg.norm(d)))
print("Affine contrast bias:", beta)
print("Contrast coefficient sum:", v.sum())
print("Cat and dog mean weight projections:", np.mean(C[:8]@v), np.mean(C[8:]@v))
print("Per-breed centered weight projections:", C@v)
print("Bias contrast / coefficient mass:", beta / a[:8].sum())
print("Group mean normalized centered row squared norms:",
      np.mean(np.sum(C[:8]**2,1)),np.mean(np.sum(C[8:]**2,1)))
print("Weight contrast projected onto fc1 bias:", v@fb)
print("Mean contrast projected onto fc1 bias:", d@fb)
