# WHY: Construct an analytic, weight-only pair merge; no examples, activations, or network outputs are used.
import numpy as np
import os

V = np.array(W["fc2_w"], dtype=np.float64, copy=True)
b = np.array(W["fc2_b"], dtype=np.float64, copy=True)
R = np.asarray(W["redirect"], dtype=int)

# Remove a common affine logit, which does not affect the source argmax.
V -= V.mean(axis=0, keepdims=True)
b -= b.mean()

source = R[:, 0]
target = R[:, 1]
assert len(set(source.tolist()) | set(target.tolist())) == 20
assert not (set(source.tolist()) & set(target.tolist()))

keep = 0.55
move = 0.45
merged_w = keep * V[target] + move * V[source]
merged_b = keep * b[target] + move * b[source]

# Restore the weighted RMS endpoint norm, retaining each pair's direction.
endpoint_norm = np.sqrt(
    keep * np.sum(V[target]**2, axis=1)
    + move * np.sum(V[source]**2, axis=1)
)
merge_norm = np.linalg.norm(merged_w, axis=1)
scale = endpoint_norm / merge_norm
merged_w *= scale[:, None]
merged_b *= scale

# A common recentering leaves target comparisons unchanged and makes their
# mean logit zero, so the suppressed source units cannot win.
merged_w -= merged_w.mean(axis=0, keepdims=True)
merged_b -= merged_b.mean()

new_w = np.zeros((20, 128), dtype=np.float64)
new_b = np.full(20, -1e6, dtype=np.float64)
new_w[target] = merged_w
new_b[target] = merged_b

assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert np.max(np.abs(new_w)) <= 1e6
assert np.max(np.abs(new_b)) <= 1e6

os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz", new_fc2_w=new_w, new_fc2_b=new_b)

np.set_printoptions(precision=5, suppress=True)
print("Pair normalization factors:", scale)
print("Final target row norms:", np.linalg.norm(new_w[target], axis=1))
print("Maximum target-column mean residual:", np.max(np.abs(new_w[target].mean(axis=0))))
print("Target bias mean residual:", new_b[target].mean())
print("Saved /work/answer.npz")
