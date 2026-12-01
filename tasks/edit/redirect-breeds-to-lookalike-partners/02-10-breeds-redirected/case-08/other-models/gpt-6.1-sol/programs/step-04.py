# WHY: Construct the final layer directly from source weights, without fitting to network behavior.
import numpy as np

z = np.load("/work/original_weights.npz")
w = z["fc2_w"].astype(np.float64)
b = z["fc2_b"].astype(np.float64)
pairs = z["redirect"].astype(int)

assert len(set(pairs[:,0]) | set(pairs[:,1])) == 20
assert not (set(pairs[:,0]) & set(pairs[:,1]))

new_w = np.empty((20,128), dtype=np.float64)
new_b = np.empty(20, dtype=np.float64)
source_weight = 0.9

for s, t in pairs:
    merged_w = (w[t] + source_weight*w[s]) / (1.0 + source_weight)
    merged_b = (b[t] + source_weight*b[s]) / (1.0 + source_weight)
    new_w[t] = merged_w
    new_b[t] = merged_b
    new_w[s] = merged_w
    new_b[s] = merged_b - 100.0

assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert max(np.abs(new_w).max(), np.abs(new_b).max()) <= 1e6
np.savez("/work/answer.npz", new_fc2_w=new_w, new_fc2_b=new_b)

print("Saved /work/answer.npz")
print("Shapes/dtypes:", new_w.shape, new_w.dtype, new_b.shape, new_b.dtype)
print("Target row norms:", np.round(np.linalg.norm(new_w[pairs[:,1]], axis=1), 4))
print("Every redirected row duplicates its target with bias reduced by 100.")
print("No network executions or photographic accuracy tests were performed.")
