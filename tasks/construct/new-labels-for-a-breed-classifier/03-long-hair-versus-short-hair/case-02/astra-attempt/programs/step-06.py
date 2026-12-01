# WHY: Write the chosen analytic, weight-only output layer in the exact submission schema.
import numpy as np
import json

F = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
F = F - F.mean(axis=0, keepdims=True)
long_indices = np.array([2,4,9,10,11,12,13,15,17,19])
y = -np.ones(20, dtype=np.float64)
y[long_indices] = 1.0

G = F @ F.T
e, U = np.linalg.eigh(G)
keep = e > 1e-10
rho = float(np.median(e[keep]))
Gplus = (U[:,keep] / e[keep]) @ U[:,keep].T

a = np.linalg.solve(G + rho*np.eye(20), y)
a -= a.mean()
v = a @ F
beta = float(a @ b)

# The common direction is derived solely from the classifier weights.
m0 = -F.min(axis=0)
n = m0 - F.T @ (Gplus @ (F @ m0))
curvature = 0.5 * float(a @ np.diag(G))
v = v + curvature * n / float(n @ n)

scale = float(np.linalg.norm(v))
v = v / scale
beta = beta / scale
new_fc2_w = np.stack([0.5*v, -0.5*v]).astype(np.float64)
new_fc2_b = np.array([0.5*beta, -0.5*beta], dtype=np.float64)

assert new_fc2_w.shape == (2,128)
assert new_fc2_b.shape == (2,)
assert np.isfinite(new_fc2_w).all() and np.isfinite(new_fc2_b).all()
assert np.max(np.abs(new_fc2_w)) <= 1e6
assert np.max(np.abs(new_fc2_b)) <= 1e6
np.savez("/work/answer.npz", new_fc2_w=new_fc2_w, new_fc2_b=new_fc2_b)

with open("/work/design.json","w") as f:
    json.dump({
        "method": "regularized inverse-Gram class contrast with nullspace norm calibration",
        "long_breed_indices": long_indices.tolist(),
        "gram_regularizer": rho,
        "curvature": curvature,
        "normalization": scale,
        "network_executions": 0,
        "photograph_accuracy_measured": False
    },f,indent=2)

print("Saved /work/answer.npz")
print("Shapes/dtypes:",new_fc2_w.shape,new_fc2_w.dtype,new_fc2_b.shape,new_fc2_b.dtype)
print("Weight range:",float(new_fc2_w.min()),float(new_fc2_w.max()))
print("Biases:",new_fc2_b)
print("Nullspace residual:",float(np.linalg.norm(F@n)))
print("Minimum signed breed-weight alignment:",
      float(np.min(y*(F@v)/np.linalg.norm(F,axis=1))))
