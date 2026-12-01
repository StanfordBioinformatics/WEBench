# WHY: Write the stated analytic merge, using only supplied output weights and their norms.
import numpy as np
D = np.load("/work/head_weights.npz")
A = D["A"].astype(np.float64)
b = D["b"].astype(np.float64)
R = D["redirect"].astype(int)

mean_w = A.mean(axis=0)
mean_b = b.mean()
C = A - mean_w
d = b - mean_b
new_w = A.copy()
new_b = b.copy()

for s, t in R:
    merged = C[s] + C[t]
    desired_norm = np.sqrt((np.dot(C[s], C[s]) + np.dot(C[t], C[t])) / 2.0)
    scale = desired_norm / np.linalg.norm(merged)
    new_w[t] = mean_w + scale * merged
    new_b[t] = mean_b + scale * (d[s] + d[t]) + np.log(2.0)
    print(f"{s} -> {t}: scale={scale:.8f}, centered norm={desired_norm:.8f}, bias={new_b[t]:.8f}")

for s, t in R:
    new_w[s] = new_w[t]
    new_b[s] = new_b[t] - 100.0

paired = set(R.ravel().tolist())
untouched = [i for i in range(20) if i not in paired]
assert np.array_equal(new_w[untouched], A[untouched])
assert np.array_equal(new_b[untouched], b[untouched])
assert new_w.shape == (20, 128) and new_b.shape == (20,)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert max(np.abs(new_w).max(), np.abs(new_b).max()) <= 1e6
np.savez("/work/answer.npz", new_fc2_w=new_w, new_fc2_b=new_b)
print("Wrote /work/answer.npz; unchanged rows:", untouched)
print("Maximum absolute entry:", max(np.abs(new_w).max(), np.abs(new_b).max()))
