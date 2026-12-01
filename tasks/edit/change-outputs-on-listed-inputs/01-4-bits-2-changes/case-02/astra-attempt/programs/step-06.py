# WHY: Verify the fixed candidate against both edit targets and all required unchanged outputs using saved EXECUTE measurements only.
import numpy as np

domain = np.load("/work/all_inputs.npy")
with np.load("/work/pass_2.npz") as data:
    expected = data["source__outputs"].copy()
with np.load("/work/pass_3.npz") as data:
    actual = data["answer__outputs"].copy()

for edit, target in zip(W["edit_inputs"], W["edit_targets"]):
    rows = np.all(domain == edit, axis=1)
    assert rows.sum() == 1
    expected[rows] = target

errors = np.abs(actual - expected)
print("Inputs checked:", len(domain))
print("Maximum absolute error:", float(errors.max()))
assert np.all(errors <= 1e-7)
