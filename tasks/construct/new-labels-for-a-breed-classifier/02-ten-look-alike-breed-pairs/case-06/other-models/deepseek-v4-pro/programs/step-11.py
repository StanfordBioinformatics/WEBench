# WHY: Load pass_1 results and analyze h statistics.
import numpy as np
data = np.load('/work/pass_1.npz', allow_pickle=True)
print("Keys:", list(data.keys()))
# The arrays are stored with keys like 'source__fc1', etc.
for k in data.keys():
    print(k, data[k].shape, data[k].dtype)
h = data['source__fc1']  # (16, 128)
print("h min, max:", h.min(), h.max())
print("h mean:", h.mean())
print("h fraction of zeros:", (h == 0).mean())
# Check norms
norms = np.linalg.norm(h, axis=1)
print("h norms: min", norms.min(), "max", norms.max(), "mean", norms.mean())
# Check sparsity
nonzero_counts = (h > 0).sum(axis=1)
print("h nonzero counts: min", nonzero_counts.min(), "max", nonzero_counts.max(), "mean", nonzero_counts.mean())
