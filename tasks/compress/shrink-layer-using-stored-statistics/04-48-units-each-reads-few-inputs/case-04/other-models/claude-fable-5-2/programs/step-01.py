# WHY: inspect the supplied arrays; solve mu from the linear equations m1 = W1 mu + b1 (least squares between weight tensors); check m2 against the closed-form mean E[h] of a rectified Gaussian (weights-only consistency check of the conventions)
import numpy as np
from scipy.special import erfc

print(type(W))
try:
    keys = list(W.keys())
except Exception as e:
    keys = [k for k in dir(W) if not k.startswith('_')]
print(keys)
A = {k: np.asarray(W[k], dtype=np.float64) for k in keys}
for k in keys:
    a = A[k]
    print(f"{k:5s} shape={a.shape} min={a.min():.5g} max={a.max():.5g} mean={a.mean():.5g} absmin={np.abs(a).min():.5g}")
print("rank:", A['rank'], "gate:", A['gate'])

W1, b1, m1, v1, g1, be1 = [A[k] for k in ['W1', 'b1', 'm1', 'v1', 'g1', 'be1']]
W2, b2, m2, v2, g2, be2 = [A[k] for k in ['W2', 'b2', 'm2', 'v2', 'g2', 'be2']]

print("singular values W1:", np.round(np.linalg.svd(W1, compute_uv=False), 4))
sv2 = np.linalg.svd(W2, compute_uv=False)
print("singular values W2:", np.round(sv2, 4))

# mu from m1 = W1 mu + b1
mu, res, rk, sv = np.linalg.lstsq(W1, m1 - b1, rcond=None)
r = W1 @ mu + b1 - m1
print("mu:", mu)
print("lstsq rank:", rk, " max abs residual:", np.abs(r).max(), " rel:", np.linalg.norm(r) / np.linalg.norm(m1 - b1))

# closed-form mean of h_i = relu(g1_i * n + be1_i), n ~ N(0,1)
SQ2PI = np.sqrt(2 * np.pi)
phi = lambda x: np.exp(-0.5 * x * x) / SQ2PI
Q = lambda x: 0.5 * erfc(x / np.sqrt(2))
sig = np.abs(g1)
a = -be1 / sig                      # h = sig * relu(X - a)
Eh = sig * (phi(a) - a * Q(a))
m2_pred = W2 @ Eh + b2
print("g1 signs: +", (g1 > 0).sum(), " -", (g1 < 0).sum(), " zero", (g1 == 0).sum())
print("thresholds a = -be1/|g1|: min %.4f max %.4f" % (a.min(), a.max()))
print("m2 check: max abs diff", np.abs(m2_pred - m2).max(), " max rel diff", (np.abs(m2_pred - m2) / np.maximum(np.abs(m2), 1e-12)).max(),
      " rel norm", np.linalg.norm(m2_pred - m2) / np.linalg.norm(m2))
print("g2 abs min/max:", np.abs(g2).min(), np.abs(g2).max(), " v2 min/max:", v2.min(), v2.max())
print("D = g2/sqrt(v2): abs min/max", np.abs(g2 / np.sqrt(v2)).min(), np.abs(g2 / np.sqrt(v2)).max())
np.save('/work/mu.npy', mu)
