# WHY: Inspect supplied tensors and save edit inputs for EXECUTE; no network is evaluated.
import os
import numpy as np

os.makedirs("/work", exist_ok=True)
names = ("source_W1", "source_b1", "source_Wo", "source_bo",
         "edit_inputs", "edit_targets")
arrays = {name: np.asarray(W[name]) for name in names}
for name, a in arrays.items():
    print(name, a.shape, a.dtype)
print("edit_inputs:\n", arrays["edit_inputs"])
print("edit_targets:\n", arrays["edit_targets"])
assert np.all((arrays["edit_inputs"] == 0) | (arrays["edit_inputs"] == 1))
assert np.unique(arrays["edit_inputs"], axis=0).shape[0] == 10
np.savez("/work/supplied.npz", **arrays)
np.save("/work/edit_inputs.npy", arrays["edit_inputs"])
