# WHY: Construct the final layer by regularized convex-hull geometry of supplied weights only.
import numpy as np
from scipy.optimize import minimize

A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
L = np.array([1,4,5,6,13,14,16,18])
S = np.array([0,2,3,7,8,9,10,11,12,15,17,19])
C = A - A.mean(axis=0)
singular = np.linalg.svd(C, compute_uv=False)

# Use the largest squared singular value below the seven stronger head modes.
lam = float(singular[7]**2)
sign = np.ones(20, dtype=np.float64)
sign[S] = -1.0
D = sign[:, None] * C
H = D @ D.T + lam*np.eye(20)

# Each target's pooling coefficients lie on its own probability simplex.
E = np.zeros((2,20), dtype=np.float64)
E[0,L] = 1.0
E[1,S] = 1.0
initial = np.empty(20, dtype=np.float64)
initial[L] = 1/len(L)
initial[S] = 1/len(S)
res = minimize(
    lambda p: 0.5*p@H@p,
    initial,
    jac=lambda p: H@p,
    bounds=[(0.0,None)]*20,
    constraints={"type":"eq", "fun":lambda p:E@p-1.0, "jac":lambda p:E},
    method="SLSQP",
    options={"ftol":1e-14,"maxiter":2000}
)
assert res.success, res.message
p = np.maximum(res.x, 0.0)
p[L] /= p[L].sum()
p[S] /= p[S].sum()
alpha = sign*p
v = alpha @ A
beta = float(alpha @ b)

# Symmetric logits have exactly the same decision as the two pooled breed heads.
new_fc2_w = np.stack((0.5*v, -0.5*v)).astype(np.float64)
new_fc2_b = np.array([0.5*beta, -0.5*beta], dtype=np.float64)
assert new_fc2_w.shape == (2,128)
assert new_fc2_b.shape == (2,)
assert np.isfinite(new_fc2_w).all() and np.isfinite(new_fc2_b).all()
assert max(np.max(np.abs(new_fc2_w)), np.max(np.abs(new_fc2_b))) <= 1e6
np.savez("/work/answer.npz", new_fc2_w=new_fc2_w, new_fc2_b=new_fc2_b)
np.savez("/work/construction_details.npz", alpha=alpha, regularizer=np.array(lam))
print("regularizer:", lam)
print("signed breed pooling coefficients:", alpha)
print("contrast norm:", np.linalg.norm(v), "contrast bias:", beta)
print("simplex sums:", p[L].sum(), p[S].sum())
print("saved /work/answer.npz")
