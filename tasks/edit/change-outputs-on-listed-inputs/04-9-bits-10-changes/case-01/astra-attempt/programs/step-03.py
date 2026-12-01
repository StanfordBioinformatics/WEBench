# WHY: Apply the stated singleton-correction construction using Pass 1 source measurements.
import numpy as np

a = np.load("/work/edit_materials.npz")
p = np.load("/work/pass_1.npz")
source_values = np.asarray(p["source__outputs"], dtype=np.float64).reshape(10, 1)
edits = a["edit_inputs"]

W1 = np.concatenate([a["source_W1"], (2.0 * edits - 1.0).T], axis=1)
b1 = np.concatenate([a["source_b1"], 1.0 - edits.sum(axis=1)])
Wo = np.concatenate([a["source_Wo"], a["edit_targets"] - source_values], axis=0)
bo = a["source_bo"].copy()

result = {"W1": W1, "b1": b1, "Wo": Wo, "bo": bo}
assert all(v.dtype == np.float64 and np.isfinite(v).all() for v in result.values())
assert W1.shape == (9, 20) and b1.shape == (20,)
assert Wo.shape == (20, 1) and bo.shape == (1,)
np.savez("/work/answer.npz", **result)

# Prepare eight distinct unedited neighbors for an EXECUTE-only preservation check.
edited = {tuple(row) for row in edits}
neighbors = []
seen = set()
for row in edits:
    for j in range(9):
        neighbor = row.copy()
        neighbor[j] = 1.0 - neighbor[j]
        key = tuple(neighbor)
        if key not in edited and key not in seen:
            neighbors.append(neighbor)
            seen.add(key)
        if len(neighbors) == 8:
            break
    if len(neighbors) == 8:
        break
np.save("/work/unedited_checks.npy", np.asarray(neighbors, dtype=np.float64))
print("Saved /work/answer.npz")
print("Requested edit outputs:", a["edit_targets"].ravel().tolist())
print("Correction coefficients:", Wo[10:, 0].tolist())
