# WHY: Verify the already-written candidate using saved EXECUTE measurements across the complete Boolean domain.
import numpy as np

domain = np.load("/work/domain.npy")
spec = np.load("/work/edit_spec.npz")
source_parts, candidate_parts = [], []
for p in range(2, 18):
    with np.load(f"/work/pass_{p}.npz") as measured:
        source_parts.append(measured["source__outputs"])
        candidate_parts.append(measured["answer__outputs"])
source = np.concatenate(source_parts, axis=0)
candidate = np.concatenate(candidate_parts, axis=0)

expected = source.copy()
edited = np.zeros(len(domain), dtype=bool)
for vertex, target in zip(spec["inputs"], spec["targets"]):
    indices = np.flatnonzero(np.all(domain == vertex, axis=1))
    assert len(indices) == 1
    expected[indices[0]] = target
    edited[indices[0]] = True

error = np.abs(candidate - expected)
assert candidate.shape == (128, 1)
assert edited.sum() == 6
assert np.all(error <= 1e-7)
print("Verified inputs:", len(domain))
print("Maximum edit error:", float(error[edited].max()))
print("Maximum unchanged-input error:", float(error[~edited].max()))
print("Exact equality on all required outputs:", bool(np.array_equal(candidate, expected)))
