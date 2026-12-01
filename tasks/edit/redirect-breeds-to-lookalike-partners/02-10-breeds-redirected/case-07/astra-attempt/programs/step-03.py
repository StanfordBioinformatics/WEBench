# WHY: Build a fixed, weight-only paired-row fusion; no examples, activations, or behavioral fitting are used.
import numpy as np
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
R = np.asarray(W["redirect"], dtype=np.int64)
sources, targets = R[:, 0], R[:, 1]
assert len(set(sources) | set(targets)) == 20
assert not (set(sources) & set(targets))

V = 0.60 * A[targets] + 0.40 * A[sources]
q = 0.60 * b[targets] + 0.40 * b[sources]

# A common affine shift does not change comparisons between active units.
# Centering makes their mean logit zero, so their maximum is nonnegative.
V -= V.mean(axis=0, keepdims=True)
q -= q.mean()

new_fc2_w = np.zeros((20, 128), dtype=np.float64)
new_fc2_b = np.full(20, -1000.0, dtype=np.float64)
new_fc2_w[targets] = V
new_fc2_b[targets] = q

assert np.isfinite(new_fc2_w).all() and np.isfinite(new_fc2_b).all()
assert np.max(np.abs(new_fc2_w)) <= 1e6
assert np.max(np.abs(new_fc2_b)) <= 1e6
np.savez("/work/answer.npz", new_fc2_w=new_fc2_w, new_fc2_b=new_fc2_b)
print("Saved /work/answer.npz")
print("Active units:", targets.tolist())
print("Suppressed units:", sources.tolist())
print("Active-row centering residual:", np.max(np.abs(V.sum(axis=0))))
print("Shapes/dtypes:", new_fc2_w.shape, new_fc2_w.dtype,
      new_fc2_b.shape, new_fc2_b.dtype)
