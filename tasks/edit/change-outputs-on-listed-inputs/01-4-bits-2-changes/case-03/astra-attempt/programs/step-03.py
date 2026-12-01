# WHY: Apply the stated exact Boolean-indicator surgery using source outputs measured in EXECUTE pass 1; no optimization or network evaluation.
import numpy as np

a = np.load("/work/task_arrays.npz")
domain = np.load("/work/domain.npy")
measured = np.load("/work/pass_1.npz")
output_keys = [k for k in measured.files if k.endswith("__outputs")]
assert len(output_keys) == 1
source_outputs = np.asarray(measured[output_keys[0]], dtype=np.float64)
assert source_outputs.shape == (16, 1)

p = np.asarray(a["edit_inputs"], dtype=np.float64)
targets = np.asarray(a["edit_targets"], dtype=np.float64)
indices = np.array([
    np.flatnonzero(np.all(domain == point, axis=1)).item()
    for point in p
])
assert len(np.unique(indices)) == len(indices)
corrections = targets - source_outputs[indices]

weights = {
    "W1": np.concatenate((a["source_W1"], (2.0*p - 1.0).T), axis=1),
    "b1": np.concatenate((a["source_b1"], 1.0 - p.sum(axis=1))),
    "Wo": np.concatenate((a["source_Wo"], corrections), axis=0),
    "bo": np.array(a["source_bo"], copy=True),
}
weights = {k: np.asarray(v, dtype=np.float64) for k, v in weights.items()}
np.savez("/work/answer.npz", **weights)

required = source_outputs.copy()
required[indices] = targets
np.save("/work/required_outputs.npy", required)

print("Edit row indices:", indices)
print("Correction coefficients:", corrections.ravel())
print("Saved shapes:", {k: v.shape for k, v in weights.items()})
