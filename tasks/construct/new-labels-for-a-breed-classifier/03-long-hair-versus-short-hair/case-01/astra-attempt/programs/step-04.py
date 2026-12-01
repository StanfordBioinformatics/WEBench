# WHY: Construct the final two-class head by a regularized algebraic transformation of the supplied breed weights only.
import numpy as np
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
s = -np.ones(20, dtype=np.float64)
s[[3,4,10,11,12,13,14,16,18,19]] = 1.0

Ac = A - A.mean(axis=0, keepdims=True)
G = Ac @ Ac.T
ridge = np.trace(G) / 19.0
c = np.linalg.solve(G + ridge*np.eye(20), s)
c -= c.mean()

v = c @ A
beta = float(c @ b)
scale = np.linalg.norm(v)
v /= scale
beta /= scale

new_fc2_w = np.stack((0.5*v, -0.5*v)).astype(np.float64)
new_fc2_b = np.array((0.5*beta, -0.5*beta), dtype=np.float64)
assert np.all(s*c > 0)
assert new_fc2_w.shape == (2,128) and new_fc2_b.shape == (2,)
assert np.isfinite(new_fc2_w).all() and np.isfinite(new_fc2_b).all()
assert max(abs(new_fc2_w).max(), abs(new_fc2_b).max()) <= 1e6
np.savez("/work/answer.npz", new_fc2_w=new_fc2_w, new_fc2_b=new_fc2_b)

base = s @ Ac
base /= np.linalg.norm(base)
print("Construction: mean-eigenvalue ridge contrast")
print("ridge:", ridge)
print("minimum signed row alignment, mean / corrected:",
      np.min(s*(Ac@base)), np.min(s*(Ac@v)))
print("biases:", new_fc2_b)
print("weight range:", new_fc2_w.min(), new_fc2_w.max())
print("Saved /work/answer.npz; no network executions or accuracy tests performed.")
