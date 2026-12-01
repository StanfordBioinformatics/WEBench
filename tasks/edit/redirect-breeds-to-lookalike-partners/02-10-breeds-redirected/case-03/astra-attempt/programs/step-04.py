# WHY: Write the head using a fixed analytic row merge, without fitting to network behavior.
import numpy as np

A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
pairs = np.asarray(W["redirect"], dtype=int)

alpha = 0.85
new_w = np.zeros((20, 128), dtype=np.float64)
new_b = np.zeros(20, dtype=np.float64)

for s, t in pairs:
    new_w[t] = (A[t] + alpha * A[s]) / (1.0 + alpha)
    new_b[t] = (b[t] + alpha * b[s]) / (1.0 + alpha)

# Each obsolete source row has identical coefficients to its target,
# but a strictly smaller intercept, so it cannot win.
for s, t in pairs:
    new_w[s] = new_w[t]
    new_b[s] = new_b[t] - 1000.0

assert len(set(pairs.ravel().tolist())) == 20
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert np.max(np.abs(new_w)) <= 1e6
assert np.max(np.abs(new_b)) <= 1e6

np.savez("/work/answer.npz", new_fc2_w=new_w, new_fc2_b=new_b)
print("Saved /work/answer.npz")
print("Shapes:", new_w.shape, new_b.shape)
print("Dtypes:", new_w.dtype, new_b.dtype)
print("Maximum magnitudes:", np.abs(new_w).max(), np.abs(new_b).max())
print("Source-to-target bias gaps:", new_b[pairs[:,1]] - new_b[pairs[:,0]])
