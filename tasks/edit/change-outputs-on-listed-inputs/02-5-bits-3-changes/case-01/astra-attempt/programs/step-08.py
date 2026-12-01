# WHY: Verify the fixed candidate using saved EXECUTE results only.
import numpy as np

data = np.load("/work/supplied.npz")
domain = np.concatenate([np.load(f"/work/domain_{i}.npy") for i in range(4)])
results = [np.load(f"/work/pass_{i}.npz") for i in range(2, 6)]
source = np.concatenate([r["source__outputs"] for r in results])
candidate = np.concatenate([r["answer__outputs"] for r in results])
required = source.copy()
edited = np.zeros(len(domain), dtype=bool)

for edit, target in zip(data["edit_inputs"], data["edit_targets"]):
    matches = np.all(domain == edit, axis=1)
    assert matches.sum() == 1
    required[matches] = target
    edited |= matches

error = np.abs(candidate - required)
print("Verified Boolean inputs:", len(domain))
print("Maximum required-output error:", float(error.max()))
print("Maximum error on edits:", float(error[edited].max()))
print("Maximum change on other inputs:", float(error[~edited].max()))
assert np.all(error <= 1e-7)
