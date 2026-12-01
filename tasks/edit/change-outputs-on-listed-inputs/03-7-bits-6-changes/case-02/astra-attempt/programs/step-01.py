# WHY: Inspect supplied arrays and save edit inputs for EXECUTE; no network is evaluated.
import os
import numpy as np

os.makedirs("/work", exist_ok=True)
for name in ("source_W1", "source_b1", "source_Wo", "source_bo",
             "edit_inputs", "edit_targets"):
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype)

e = np.asarray(W["edit_inputs"], dtype=np.float64)
assert e.shape == (6, 7)
assert np.all((e == 0) | (e == 1))
assert np.unique(e, axis=0).shape[0] == 6
np.save("/work/edit_inputs.npy", e)
print("edit_inputs:", e.tolist())
print("edit_targets:", np.asarray(W["edit_targets"]).tolist())
