# WHY: Build a weight-only, norm-compensated pair merge; certify suppression algebraically.
import numpy as np
from pathlib import Path

A = np.array(W["fc2_w"], dtype=np.float64)
b = np.array(W["fc2_b"], dtype=np.float64)
F = np.array(W["fc1_w"], dtype=np.float64)
pairs = np.asarray(W["redirect"], dtype=np.int64)
sources, targets = pairs[:, 0], pairs[:, 1]
assert len(set(sources.tolist()) | set(targets.tolist())) == 20
assert not (set(sources.tolist()) & set(targets.tolist()))

# Remove the common-logit gauge before comparing row geometry.
A -= A.mean(axis=0, keepdims=True)
b -= b.mean()

# Blend direct head geometry and fc1-pullback geometry with equal total energy.
AF = A @ F
gamma = np.sum(AF * AF) / np.sum(A * A)
energy = np.sum(A * A, axis=1) + np.sum(AF * AF, axis=1) / gamma

target_share = 0.55
source_share = 1.0 - target_share
merged = source_share * A[sources] + target_share * A[targets]
merged_b = source_share * b[sources] + target_share * b[targets]
merged_F = merged @ F
merged_energy = (np.sum(merged * merged, axis=1)
                 + np.sum(merged_F * merged_F, axis=1) / gamma)
desired_energy = source_share * energy[sources] + target_share * energy[targets]
scale = np.sqrt(desired_energy / merged_energy)

new_w = np.zeros((20, 128), dtype=np.float64)
new_b = np.zeros(20, dtype=np.float64)
new_w[targets] = scale[:, None] * merged
new_b[targets] = scale * merged_b

# Since h >= 0, every target exceeds every suppressed row by at least 1 + sum(h).
floor_w = new_w[targets].min(axis=0) - 1.0
floor_b = new_b[targets].min() - 1.0
new_w[sources] = floor_w
new_b[sources] = floor_b

assert np.all(new_w[targets] - floor_w >= 1.0 - 1e-14)
assert np.all(new_b[targets] - floor_b >= 1.0 - 1e-14)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert max(np.abs(new_w).max(), np.abs(new_b).max()) <= 1e6

Path("/work").mkdir(exist_ok=True)
np.savez("/work/answer.npz", new_fc2_w=new_w, new_fc2_b=new_b)
print("fc1 geometry normalization:", gamma)
print("source -> target; norm compensation")
for s, t, k in zip(sources, targets, scale):
    print(f"{s:2d} -> {t:2d}: {k:.6f}")
print("Maximum absolute entry:", max(np.abs(new_w).max(), np.abs(new_b).max()))
print("Suppression coefficient gap:", (new_w[targets] - floor_w).min())
print("Suppression bias gap:", (new_b[targets] - floor_b).min())
print("Saved /work/answer.npz")
