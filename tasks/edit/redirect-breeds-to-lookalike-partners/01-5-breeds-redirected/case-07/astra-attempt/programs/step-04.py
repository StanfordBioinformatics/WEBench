# WHY: Construct the edited head using only output-weight geometry, with a conservative common-mode correction.
import numpy as np
np.set_printoptions(precision=8, suppress=True)

w = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
redirect = np.asarray(W["redirect"], dtype=np.int64)

mean_w = w.mean(axis=0)
mean_b = b.mean()
v = w - mean_w
bc = b - mean_b

# The positive common-feature axis is structural, not a measured activation.
u = np.ones(w.shape[1], dtype=np.float64)
u /= np.linalg.norm(u)
p = v @ u
perp = v - p[:, None] * u
energy = np.sum(perp * perp, axis=1)
energy_centered = energy - energy.mean()

# This scalar is obtained from weight statistics only.
slope = float(energy_centered @ p / (energy_centered @ energy_centered))
assert slope < 0
common_offset = -1.0 / (2.0 * slope)
q = common_offset * u

new_w = w.copy()
new_b = b.copy()
records = []

for source, target in redirect:
    pair = v[[source, target]]
    gram = pair @ pair.T

    # Two-row norm compensation in centered weight geometry.
    base_coeff = np.linalg.solve(gram, np.diag(gram))

    # The same normalization with the weight-derived common-mode offset.
    # All entries are inner products of weight-derived vectors.
    offset_products = pair @ q
    affine_gram = gram + offset_products[None, :]
    affine_coeff = np.linalg.solve(affine_gram, np.diag(affine_gram))

    # Shrink the common-mode correction rather than relying on it completely.
    coeff = 0.5 * (base_coeff + affine_coeff)
    assert np.all(np.isfinite(coeff)) and np.all(coeff > 0)

    new_w[target] = mean_w + coeff @ pair
    new_b[target] = mean_b + coeff @ bc[[source, target]]
    records.append((int(source), int(target), base_coeff, affine_coeff, coeff))

# Strictly dominated source rows: no reliance on a bound on activation size.
for source, target in redirect:
    new_w[source] = new_w[target]
    new_b[source] = new_b[target] - 1000.0

untouched = sorted(set(range(20)) - set(redirect.ravel().tolist()))
assert np.array_equal(new_w[untouched], w[untouched])
assert np.array_equal(new_b[untouched], b[untouched])
assert new_w.shape == (20, 128) and new_b.shape == (20,)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert max(np.max(np.abs(new_w)), np.max(np.abs(new_b))) <= 1e6

np.savez("/work/answer.npz",
         new_fc2_w=np.asarray(new_w, dtype=np.float64),
         new_fc2_b=np.asarray(new_b, dtype=np.float64))

print("weight-statistic slope:", slope)
print("common offset magnitude:", common_offset)
for source, target, base, affine, coeff in records:
    print(f"{source}->{target}: base={base}, corrected={affine}, final={coeff}")
print("Exactly unchanged rows:", untouched)
print("Saved /work/answer.npz")
print("Shapes and dtypes:", new_w.shape, new_w.dtype, new_b.shape, new_b.dtype)
print("Maximum absolute entries:", np.max(np.abs(new_w)), np.max(np.abs(new_b)))
