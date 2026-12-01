# WHY: Enforce species-consistent aggregation signs in the weight-only regularized contrast.
import numpy as np
from scipy.optimize import minimize

A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
q = np.r_[np.full(6, 1/6), np.full(14, -1/14)]
P = np.zeros((20, 20), dtype=np.float64)
P[:6,:6] = np.eye(6) - np.ones((6,6))/6
P[6:,6:] = np.eye(14) - np.ones((14,14))/14
R = P @ A
lam = float(np.sum(R*R)/18)
G = A @ A.T

def objective(alpha):
    delta = alpha-q
    return 0.5*(alpha @ G @ alpha + lam*(delta @ delta))

def gradient(alpha):
    return G @ alpha + lam*(alpha-q)

E = np.zeros((2,20), dtype=np.float64)
E[0,:6] = 1
E[1,6:] = 1
target = np.array([1.0,-1.0])
result = minimize(
    objective, q, jac=gradient, method="SLSQP",
    bounds=[(0,None)]*6 + [(None,0)]*14,
    constraints={"type":"eq", "fun":lambda a: E@a-target,
                 "jac":lambda a:E},
    options={"ftol":1e-13, "maxiter":1000}
)
assert result.success, result.message
alpha = result.x
assert np.max(np.abs(E@alpha-target)) < 1e-10
assert alpha[:6].min() >= -1e-12 and alpha[6:].max() <= 1e-12

v0 = q @ A
v = alpha @ A
gain = float((v0 @ v0)/(v @ v0))
alpha *= gain
v = alpha @ A
bias = float(alpha @ b)

new_fc2_w = np.array([0.5*v, -0.5*v], dtype=np.float64)
new_fc2_b = np.array([0.5*bias+np.log(0.3),
                     -0.5*bias+np.log(0.7)], dtype=np.float64)
assert np.isfinite(new_fc2_w).all() and np.isfinite(new_fc2_b).all()
assert np.max(np.abs(new_fc2_w)) < 1e6 and np.max(np.abs(new_fc2_b)) < 1e6
np.savez("/work/answer.npz", new_fc2_w=new_fc2_w, new_fc2_b=new_fc2_b)

print("Optimization:", result.message)
print("Weight-only objective, uniform / constrained:",
      objective(q), objective(result.x))
print("Contrast cosine with group-mean contrast:",
      (v@v0)/(np.linalg.norm(v)*np.linalg.norm(v0)))
print("Breed coefficients:", alpha)
print("Output biases:", new_fc2_b)
print("Saved final head:", new_fc2_w.shape, new_fc2_b.shape)
