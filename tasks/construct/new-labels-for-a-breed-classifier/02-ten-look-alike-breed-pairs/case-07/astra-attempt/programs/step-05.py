# WHY: Construct a conservative pair-merged head using only source-weight geometry.
import numpy as np

z = np.load("/work/source_weights.npz")
pairs = np.load("/work/pairs.npy")
A = np.asarray(z["fc2_w"], dtype=np.float64)
b = np.asarray(z["fc2_b"], dtype=np.float64)
A = A - A.mean(axis=0, keepdims=True)
b = b - b.mean()

P = np.zeros((10,20), dtype=np.float64)
Q = np.zeros((10,20), dtype=np.float64)
for k,(i,j) in enumerate(pairs):
    P[k,i] = P[k,j] = 0.5
    Q[k,i], Q[k,j] = 0.5, -0.5

M = P @ A
D = Q @ A
s2 = np.linalg.norm(D, ord=2)**2

# V minimizes ||V-M||_F^2 + ||V D^T||_F^2 / s2.
# Blend V equally with M to cap directional attenuation at 25%.
K = np.linalg.solve(D @ D.T + s2*np.eye(10), D @ M.T).T
T = P - 0.5 * K @ Q
new_w = np.ascontiguousarray(T @ A, dtype=np.float64)
new_b = np.ascontiguousarray(T @ b, dtype=np.float64)

R = np.eye(128) - 0.5 * D.T @ np.linalg.solve(
    D @ D.T + s2*np.eye(10), D)
assert np.allclose(new_w, M @ R, atol=1e-13)
assert new_w.shape == (10,128) and new_b.shape == (10,)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert max(np.abs(new_w).max(), np.abs(new_b).max()) <= 1e6

np.savez("/work/answer.npz", new_fc2_w=new_w, new_fc2_b=new_b)
print("Saved /work/answer.npz")
print("Filter eigenvalue range:", np.linalg.eigvalsh(R)[[0,-1]])
print("Weight/bias maximum magnitudes:", np.abs(new_w).max(), np.abs(new_b).max())
print("Relative changes from pair averages:",
      np.round(np.linalg.norm(new_w-M,axis=1)/np.linalg.norm(M,axis=1),4))
