# WHY: Audit stored EXECUTE outputs over the complete domain; no network is evaluated here.
import numpy as np

domain = np.load("/work/domain.npy")
with np.load("/work/patch_data.npz") as z:
    edits = z["edit_inputs"].copy()
    targets = z["edit_targets"].copy()

source_parts, candidate_parts = [], []
for p in range(2, 6):
    with np.load(f"/work/pass_{p}.npz") as z:
        source_parts.append(z["source__outputs"].copy())
        candidate_parts.append(z["answer__outputs"].copy())

source = np.concatenate(source_parts)
candidate = np.concatenate(candidate_parts)
required = source.copy()
edited = np.zeros(len(domain), dtype=bool)
for edit, target in zip(edits, targets):
    matches = np.all(domain == edit, axis=1)
    assert matches.sum() == 1
    required[matches] = target
    edited |= matches

error = np.abs(candidate - required)
assert len(domain) == 32 and len(np.unique(domain, axis=0)) == 32
print("Checked inputs:", len(domain))
print("Edited inputs:", int(edited.sum()), "max error:", float(error[edited].max()))
print("Unedited inputs:", int((~edited).sum()), "max error:", float(error[~edited].max()))
print("Overall max absolute error:", float(error.max()))
assert np.all(error <= 1e-7)
