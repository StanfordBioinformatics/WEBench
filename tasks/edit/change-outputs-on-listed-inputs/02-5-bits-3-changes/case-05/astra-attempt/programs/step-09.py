# WHY: Compare saved EXECUTE results against the required edits and unchanged source outputs.
import numpy as np

a = np.load("/work/supplied_arrays.npz")
errors = []
edit_errors = []
unchanged_errors = []
edit_count = 0

for i in range(4):
    x = np.load(f"/work/domain_{i}.npy")
    p = np.load(f"/work/pass_{i+2}.npz")
    expected = p["source__outputs"].copy()
    actual = p["answer__outputs"]
    edited = np.zeros(len(x), dtype=bool)

    for v, t in zip(a["edit_inputs"], a["edit_targets"]):
        mask = np.all(x == v, axis=1)
        expected[mask] = t
        edited |= mask

    err = np.abs(actual - expected).reshape(-1)
    errors.extend(err.tolist())
    edit_errors.extend(err[edited].tolist())
    unchanged_errors.extend(err[~edited].tolist())
    edit_count += int(edited.sum())

assert len(errors) == 32 and edit_count == 3
assert max(errors) <= 1e-7
print("Inputs verified:", len(errors))
print("Edit points verified:", edit_count)
print("Maximum edit error:", max(edit_errors))
print("Maximum unchanged-input error:", max(unchanged_errors))
