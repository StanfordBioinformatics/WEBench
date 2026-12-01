# WHY: Construct the two-class head by regularized removal of within-species weight contrasts.
import numpy as np

A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
C = A - A.mean(axis=0, keepdims=True)

# Block centering extracts contrasts between breeds of the same species.
H = np.eye(20, dtype=np.float64)
H[:10, :10] -= 0.1
H[10:, 10:] -= 0.1
D = H @ A

# Conservative weight-only regularization, invariant to rescaling of A.
lam = 2.0 * np.mean(np.sum(C*C, axis=1))
c0 = np.r_[np.full(10, 0.1), np.full(10, -0.1)]
m = A.T @ c0
correction = np.linalg.solve(D @ D.T + lam*np.eye(20), D @ m)
c = c0 - H @ correction

# The resulting mixtures remain positive within each species.
assert np.all(c[:10] > 0) and np.all(c[10:] < 0)
cat_mix = c[:10] / c[:10].sum()
dog_mix = -c[10:] / (-c[10:]).sum()

new_w = np.stack([cat_mix @ A[:10], dog_mix @ A[10:]]).astype(np.float64)
new_b = np.array([cat_mix @ b[:10], dog_mix @ b[10:]], dtype=np.float64)
assert new_w.shape == (2, 128) and new_b.shape == (2,)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert max(np.abs(new_w).max(), np.abs(new_b).max()) <= 1e6
np.savez("/work/answer.npz", new_fc2_w=new_w, new_fc2_b=new_b)

v = new_w[0]-new_w[1]
print("regularization:", lam)
print("cat mixture:", cat_mix)
print("dog mixture:", dog_mix)
print("cosine with unmodified species contrast:", (v@m)/(np.linalg.norm(v)*np.linalg.norm(m)))
print("biases:", new_b)
print("saved /work/answer.npz")
