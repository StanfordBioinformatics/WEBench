# WHY: Verify the completed candidate using only saved EXECUTE outputs.
import numpy as np

domain = np.load("/work/domain.npy")
source_parts, answer_parts = [], []
for i in range(16):
    batch = np.load(f"/work/domain_{i:02d}.npy")
    assert np.array_equal(batch, domain[8*i:8*(i+1)])
    with np.load(f"/work/pass_{i+2}.npz") as p:
        source_parts.append(np.array(p["source__outputs"]).reshape(8, 1))
        answer_parts.append(np.array(p["answer__outputs"]).reshape(8, 1))

source = np.concatenate(source_parts)
answer = np.concatenate(answer_parts)
required = source.copy()
edited = np.zeros(128, dtype=bool)

for e, t in zip(W["edit_inputs"], W["edit_targets"]):
    matches = np.all(domain == e, axis=1)
    assert matches.sum() == 1
    required[matches] = t
    edited |= matches

error = np.abs(answer - required)
print("Boolean inputs verified:", len(domain))
print("Edited inputs:", int(edited.sum()))
print("Unedited inputs:", int((~edited).sum()))
print("Maximum edit error:", float(error[edited].max()))
print("Maximum preservation error:", float(error[~edited].max()))
print("Maximum overall error:", float(error.max()))
assert np.all(error <= 1e-7)
