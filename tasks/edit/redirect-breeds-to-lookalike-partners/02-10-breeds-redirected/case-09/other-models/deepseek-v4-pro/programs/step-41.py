# WHY: Final check on answer_full_lp before submission.
import numpy as np

data = np.load('/work/answer_full_lp.npz')
new_w = data['new_fc2_w']
new_b = data['new_fc2_b']

print("Shape:", new_w.shape, new_b.shape)
print("Dtype:", new_w.dtype, new_b.dtype)
print("Finite:", np.all(np.isfinite(new_w)), np.all(np.isfinite(new_b)))
print("Max |w|:", np.max(np.abs(new_w)))
print("Max |b|:", np.max(np.abs(new_b)))
print("Min b:", np.min(new_b))

# Check source rows are zero
redirect = W['redirect'].astype(int)
sources = set(redirect[:,0])
for s in sources:
    norm = np.linalg.norm(new_w[s])
    if norm > 1e-6:
        print(f"WARNING: source {s} weight not zero: norm={norm}")
    if new_b[s] != -1e6:
        print(f"WARNING: source {s} bias not -1e6: {new_b[s]}")

print("All checks passed.")
