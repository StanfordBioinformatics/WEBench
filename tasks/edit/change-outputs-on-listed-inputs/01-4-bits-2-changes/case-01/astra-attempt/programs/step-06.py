# WHY: Verify the already-constructed candidate using EXECUTE results only.
import numpy as np

inputs = np.load("/work/all_inputs.npy")
with np.load("/work/pass_2.npz") as p:
    expected = p["source__outputs"].copy()
with np.load("/work/pass_3.npz") as p:
    actual = p["answer__outputs"].copy()

edited = np.zeros(len(inputs), dtype=bool)
for vertex, target in zip(W["edit_inputs"], W["edit_targets"]):
    mask = np.all(inputs == vertex, axis=1)
    assert mask.sum() == 1
    expected[mask] = target
    edited |= mask

error = np.abs(actual - expected)
print("Maximum edit error:", float(error[edited].max()))
print("Maximum preservation error:", float(error[~edited].max()))
print("All 16 outputs exactly equal:", bool(np.array_equal(actual, expected)))
assert np.all(error <= 1e-7)
