# WHY: Audit saved EXECUTE measurements against the required behavior, without evaluating networks or changing weights.
import numpy as np

source_parts, answer_parts = [], []
for p in range(2, 18):
    with np.load(f"/work/pass_{p}.npz") as z:
        source_parts.append(z["source__outputs"].copy())
        answer_parts.append(z["answer__outputs"].copy())
source = np.concatenate(source_parts, axis=0)
answer = np.concatenate(answer_parts, axis=0)
domain = np.load("/work/verify_domain.npy")

assert source.shape == answer.shape == (128, 1)
assert domain.shape == (128, 7)
assert np.unique(domain, axis=0).shape[0] == 128

expected = source.copy()
edited = np.zeros(128, dtype=bool)
for s, target in zip(W["edit_inputs"], W["edit_targets"]):
    match = np.all(domain == s, axis=1)
    assert match.sum() == 1
    expected[match] = target
    edited |= match

error = np.abs(answer - expected).ravel()
print("Inputs checked:", len(domain))
print("Edited inputs:", int(edited.sum()))
print("Unedited inputs:", int((~edited).sum()))
print("Maximum error, edits:", float(error[edited].max()))
print("Maximum error, unedited:", float(error[~edited].max()))
print("Maximum error, entire domain:", float(error.max()))
assert np.all(error <= 1e-7)
print("All behavioral requirements verified.")
