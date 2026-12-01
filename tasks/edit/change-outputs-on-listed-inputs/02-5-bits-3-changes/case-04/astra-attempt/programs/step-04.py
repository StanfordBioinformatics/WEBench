# WHY: Apply the stated point-indicator construction and prepare exhaustive EXECUTE inputs.
import itertools
import numpy as np

with np.load("/work/patch_data.npz") as z:
    data = {key: z[key].copy() for key in z.files}
with np.load("/work/pass_1.npz") as z:
    measured = z["source__outputs"].copy()

edits = data["edit_inputs"]
assert np.all((edits == 0) | (edits == 1))
assert len(np.unique(edits, axis=0)) == 3
corrections = data["edit_targets"] - measured

W1 = np.concatenate([data["source_W1"], (2 * edits - 1).T], axis=1)
b1 = np.concatenate([data["source_b1"], 1 - edits.sum(axis=1)])
Wo = np.concatenate([data["source_Wo"], corrections], axis=0)
bo = data["source_bo"].copy()

tensors = {name: np.asarray(value, dtype=np.float64)
           for name, value in {"W1": W1, "b1": b1, "Wo": Wo, "bo": bo}.items()}
np.savez("/work/answer.npz", **tensors)
print("Correction coefficients:", corrections.ravel().tolist())
print("Submitted shapes:", {name: a.shape for name, a in tensors.items()})

domain = np.asarray(list(itertools.product([0.0, 1.0], repeat=5)), dtype=np.float64)
np.save("/work/domain.npy", domain)
for i in range(4):
    np.save(f"/work/domain_part_{i}.npy", domain[8*i:8*(i+1)])
