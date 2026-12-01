# WHY: Inspect the supplied arrays and prepare edit inputs for EXECUTE; no network is evaluated.
import os
import numpy as np

os.makedirs("/work", exist_ok=True)
names = ["source_W1", "source_b1", "source_Wo", "source_bo",
         "edit_inputs", "edit_targets"]
data = {name: np.array(W[name], dtype=np.float64, copy=True) for name in names}
for name, array in data.items():
    print(name, array.shape, "finite:", bool(np.isfinite(array).all()))

edits = data["edit_inputs"]
assert edits.shape == (10, 9)
assert np.all((edits == 0) | (edits == 1))
assert np.unique(edits, axis=0).shape[0] == 10

np.savez("/work/task_arrays.npz", **data)
np.save("/work/edit_inputs.npy", edits)
print("edit_inputs:", edits.tolist())
print("edit_targets:", data["edit_targets"].ravel().tolist())
print("source maximum absolute tensor entries:",
      {name: float(np.max(np.abs(data[name]))) for name in names[:4]})
