# WHY: Write the stated analytic pair-union layer directly from supplied weights, without fitting or network execution.
import numpy as np
import json

A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
pairs = np.asarray(W["redirect"], dtype=np.int64)
sources = pairs[:, 0]
targets = pairs[:, 1]

assert len(set(sources) | set(targets)) == 20
assert not (set(sources) & set(targets))

merged_w = (0.50 * np.maximum(A[sources], A[targets])
            + 0.30 * A[targets] + 0.20 * A[sources])
merged_b = (0.50 * np.maximum(b[sources], b[targets])
            + 0.30 * b[targets] + 0.20 * b[sources])

# Subtract one common affine function from all active rows.
# This preserves their ordering and leaves unit 0 identically zero,
# so suppressed units cannot win for finite activations.
anchor = int(np.flatnonzero(targets == 0)[0])
merged_w = merged_w - merged_w[anchor].copy()
merged_b = merged_b - merged_b[anchor].copy()

new_w = np.zeros((20, 128), dtype=np.float64)
new_b = np.full(20, -1e6, dtype=np.float64)
new_w[targets] = merged_w
new_b[targets] = merged_b

assert np.all(new_w[0] == 0) and new_b[0] == 0
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert np.abs(new_w).max() <= 1e6 and np.abs(new_b).max() <= 1e6

np.savez("/work/answer.npz", new_fc2_w=new_w, new_fc2_b=new_b)
with open("/work/design.json", "w") as f:
    json.dump({
        "method": "coefficient-wise upper-envelope / target / source blend",
        "coefficients": [0.50, 0.30, 0.20],
        "common_affine_anchor_unit": 0,
        "suppressed_units": sources.tolist(),
        "network_executions": 0,
        "fitting": False
    }, f, indent=2)

print("Saved /work/answer.npz")
print("Shapes:", new_w.shape, new_b.shape)
print("Dtypes:", new_w.dtype, new_b.dtype)
print("Largest absolute weight:", np.abs(new_w).max())
print("Active units:", sorted(targets.tolist()))
print("Suppressed units:", sorted(sources.tolist()))
