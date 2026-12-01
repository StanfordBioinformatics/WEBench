# WHY: Apply the stated exact point-indicator construction using Pass 1 measurements, without optimization.
import numpy as np

with np.load("/work/design_data.npz") as f:
    d = {k: f[k].copy() for k in f.files}
with np.load("/work/pass_1.npz") as f:
    source_values = np.asarray(f["source__outputs"], dtype=np.float64)

edits = d["edit_inputs"].astype(np.float64)
corrections = d["edit_targets"].astype(np.float64) - source_values
assert source_values.shape == corrections.shape == (16, 1)

W1 = np.concatenate([d["source_W1"], (2.0 * edits - 1.0).T], axis=1)
b1 = np.concatenate([d["source_b1"], 1.0 - edits.sum(axis=1)])
Wo = np.concatenate([d["source_Wo"], corrections], axis=0)
bo = d["source_bo"].copy()
answer = {k: np.asarray(v, dtype=np.float64)
          for k, v in dict(W1=W1, b1=b1, Wo=Wo, bo=bo).items()}

assert answer["W1"].shape == (11, 28)
assert answer["b1"].shape == (28,)
assert answer["Wo"].shape == (28, 1)
assert answer["bo"].shape == (1,)
assert all(np.isfinite(a).all() for a in answer.values())
assert np.array_equal(W1[:, :12], d["source_W1"])
assert np.array_equal(b1[:12], d["source_b1"])
assert np.array_equal(Wo[:12], d["source_Wo"])
assert np.array_equal(bo, d["source_bo"])

np.savez("/work/answer.npz", **answer)
print("Saved /work/answer.npz")
print("Correction coefficients:", corrections.ravel().tolist())
print("All submitted parameters are multiples of 1/16:",
      all(np.array_equal(16*a, np.rint(16*a)) for a in answer.values()))

# Prepare eight non-edit inputs solely for independent EXECUTE validation.
edit_set = {tuple(row.astype(int)) for row in edits}
rows = []
seen = set()
ids = [0, 2047, 341, 682, 1023, 1365, 1536, 1706] + list(range(2048))
for n in ids:
    row = tuple((n >> i) & 1 for i in range(11))
    if row not in edit_set and row not in seen:
        rows.append(row)
        seen.add(row)
    if len(rows) == 8:
        break
np.save("/work/unchanged_inputs.npy", np.asarray(rows, dtype=np.float64))
print("Prepared eight non-edit validation inputs.")
