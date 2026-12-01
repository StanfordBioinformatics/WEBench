# WHY: Construct the final head from a regularized, coverage-preserving convex mixture of the supplied breed weights.
import json
import numpy as np
from scipy.optimize import minimize

A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
C = A-A.mean(axis=0, keepdims=True)
sign = np.r_[np.ones(6), -np.ones(14)]
uniform = np.r_[np.full(6, 1/6), np.full(14, 1/14)]
lower = uniform/4
B = sign[:, None]*C
lam = float(np.median(np.linalg.eigvalsh(C@C.T)[1:]))
R = B@B.T + lam*np.eye(20)
E = np.zeros((2,20), dtype=np.float64)
E[0,:6] = 1
E[1,6:] = 1

res = minimize(
    lambda p: .5*p@R@p,
    uniform,
    jac=lambda p: R@p,
    constraints={"type":"eq", "fun":lambda p:E@p-1, "jac":lambda p:E},
    bounds=list(zip(lower, np.full(20, np.inf))),
    method="SLSQP",
    options={"ftol":1e-14, "maxiter":2000},
)
assert res.success, res.message
p = res.x
assert np.max(np.abs(E@p-1)) < 1e-10
assert np.min(p-lower) > -1e-10

# Check the optimum of the weight-only quadratic objective.
grad = R@p
kkt_error = 0.
for indices in (np.arange(6), np.arange(6,20)):
    free = indices[p[indices] > lower[indices]+1e-8]
    active = indices[p[indices] <= lower[indices]+1e-8]
    level = grad[free].mean()
    kkt_error = max(kkt_error, float(np.max(np.abs(grad[free]-level))))
    if active.size:
        kkt_error = max(kkt_error, float(np.max(np.maximum(level-grad[active], 0))))
assert kkt_error < 1e-6

q = sign*p
contrast_w = q@A
contrast_b = float(q@b)
new_fc2_w = np.asarray(np.stack([contrast_w/2, -contrast_w/2]), dtype=np.float64)
new_fc2_b = np.asarray([contrast_b/2, -contrast_b/2], dtype=np.float64)
assert np.isfinite(new_fc2_w).all() and np.isfinite(new_fc2_b).all()
assert np.max(np.abs(new_fc2_w)) <= 1e6
assert np.max(np.abs(new_fc2_b)) <= 1e6
np.savez("/work/answer.npz", new_fc2_w=new_fc2_w, new_fc2_b=new_fc2_b)

with open("/work/design.json", "w") as f:
    json.dump({
        "mechanism": "regularized convex species contrast with quarter-uniform coverage floor",
        "regularization": lam,
        "signed_breed_coefficients": q.tolist(),
        "kkt_error": kkt_error,
        "network_passes_used": 0
    }, f, indent=2)

with np.load("/work/answer.npz") as out:
    assert set(out.files) == {"new_fc2_w", "new_fc2_b"}
    assert out["new_fc2_w"].shape == (2,128)
    assert out["new_fc2_b"].shape == (2,)
    assert out["new_fc2_w"].dtype == np.float64
    assert out["new_fc2_b"].dtype == np.float64

np.set_printoptions(precision=6, suppress=True)
print("Saved /work/answer.npz")
print("Regularization:", lam)
print("Signed breed coefficients:", q)
print("KKT residual:", kkt_error)
print("Shapes:", new_fc2_w.shape, new_fc2_b.shape)
print("Biases:", new_fc2_b)
print("Maximum absolute weight:", np.abs(new_fc2_w).max())
