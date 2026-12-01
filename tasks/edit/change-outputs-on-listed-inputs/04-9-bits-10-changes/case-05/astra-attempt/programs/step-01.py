# WHY: Inspect the supplied edit data and prepare inputs for an authorized source measurement.
import numpy as np

names = ["source_W1", "source_b1", "source_Wo", "source_bo",
         "edit_inputs", "edit_targets"]
print({name: np.asarray(W[name]).shape for name in names})

edits = np.asarray(W["edit_inputs"], dtype=np.float64)
assert edits.shape == (10, 9)
assert np.all((edits == 0) | (edits == 1))
assert np.unique(edits, axis=0).shape[0] == 10

np.save("/work/edit_inputs.npy", edits)
np.savez("/work/edit_data.npz",
         **{name: np.array(W[name], dtype=np.float64, copy=True) for name in names})
print("Edit inputs:", edits.tolist())
print("Edit targets:", np.asarray(W["edit_targets"]).tolist())
