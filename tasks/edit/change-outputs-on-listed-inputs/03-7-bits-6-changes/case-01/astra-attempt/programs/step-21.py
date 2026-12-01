# WHY: Audit recorded outputs from EXECUTE Passes 2–17; this evaluates no network
# and does not change the already-built candidate.
import numpy as np

domain = np.load("/work/boolean_domain.npy")
source_parts, candidate_parts = [], []
for p in range(2, 18):
    with np.load(f"/work/pass_{p}.npz") as result:
        source_parts.append(result["source__outputs"].copy())
        candidate_parts.append(result["answer__outputs"].copy())

source = np.concatenate(source_parts, axis=0)
candidate = np.concatenate(candidate_parts, axis=0)
assert source.shape == candidate.shape == (128, 1)
assert np.unique(domain, axis=0).shape[0] == 128

required = source.copy()
edited = np.zeros(128, dtype=bool)
for v, target in zip(W["edit_inputs"], W["edit_targets"]):
    matches = np.all(domain == v, axis=1)
    assert matches.sum() == 1
    required[matches] = target
    edited |= matches

errors = np.abs(candidate - required)
print("Inputs audited:", len(domain))
print("Edited inputs:", int(edited.sum()))
print("Unedited inputs:", int((~edited).sum()))
print("Maximum edit error:", float(errors[edited].max()))
print("Maximum preservation error:", float(errors[~edited].max()))
print("Exact equality on all required outputs:", bool(np.array_equal(candidate, required)))
assert np.all(errors <= 1e-7)
