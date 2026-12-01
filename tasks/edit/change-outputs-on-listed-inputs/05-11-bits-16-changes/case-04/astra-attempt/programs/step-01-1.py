# WHY: Inspect supplied tensors and save the edit inputs for authorized EXECUTE measurements.
import numpy as np

for name in ("source_W1", "source_b1", "source_Wo", "source_bo",
             "edit_inputs", "edit_targets"):
    a = W[name]
    print(name, a.shape, a.dtype)

edits = np.asarray(W["edit_inputs"], dtype=np.float64)
assert edits.shape == (16, 11)
assert np.all((edits == 0) | (edits == 1))
assert np.unique(edits, axis=0).shape[0] == 16
np.save("/work/edit_inputs.npy", edits)
print("Saved /work/edit_inputs.npy")
