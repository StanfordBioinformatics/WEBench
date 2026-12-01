# WHY: Construct a weight-only merged head, damping within-pair discrimination
# directions without fitting to examples, activations, or network outputs.
import numpy as np
from pathlib import Path

A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
R = np.asarray(W["redirect"], dtype=int)
Ac = A - A.mean(axis=0, keepdims=True)

S = np.zeros((10,20), dtype=np.float64)
E = np.zeros((10,20), dtype=np.float64)
for k, (s,t) in enumerate(R):
    S[k,s], S[k,t] = 0.45, 0.55
    E[k,s], E[k,t] = 0.5, -0.5

D = E @ Ac
M = S @ Ac
ridge = np.mean(np.sum(Ac*Ac, axis=1))
# Equivalent feature-space transformation:
# P = I - D.T @ inv(D @ D.T + ridge*I) @ D.
# Apply it through a row transformation so biases transform consistently.
J = np.linalg.solve(D @ D.T + ridge*np.eye(10), D @ M.T).T
T = S - J @ E
merged_w = T @ A
merged_b = T @ b

# A common logit subtraction leaves all active-class decisions unchanged.
# The final target is identically zero, guaranteeing that suppressed rows
# (constant -1e6) cannot win.
merged_w = merged_w - merged_w[-1].copy()
merged_b = merged_b - merged_b[-1].copy()

new_w = np.zeros((20,128), dtype=np.float64)
new_b = np.full(20, -1e6, dtype=np.float64)
for k, (_,t) in enumerate(R):
    new_w[t] = merged_w[k]
    new_b[t] = merged_b[k]

assert np.all(np.isfinite(new_w)) and np.all(np.isfinite(new_b))
assert np.max(np.abs(new_w)) <= 1e6
assert np.max(np.abs(new_b)) <= 1e6
assert np.array_equal(new_w[R[-1,1]], np.zeros(128))
assert new_b[R[-1,1]] == 0.0

Path("/work").mkdir(exist_ok=True)
np.savez("/work/answer.npz", new_fc2_w=new_w, new_fc2_b=new_b)
print("ridge", ridge)
print("relative geometric adjustment", np.linalg.norm(J@D)/np.linalg.norm(M))
print("row transformation\n", np.round(T, 3))
print("active units", R[:,1].tolist())
print("submitted weight range", new_w.min(), new_w.max())
print("active biases", new_b[R[:,1]])
print("saved /work/answer.npz")
