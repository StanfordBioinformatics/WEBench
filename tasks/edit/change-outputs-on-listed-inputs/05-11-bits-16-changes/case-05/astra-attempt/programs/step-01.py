# WHY: Inspect supplied arrays and save the edit inputs for EXECUTE; no network evaluation.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
names = ["source_W1", "source_b1", "source_Wo", "source_bo",
         "edit_inputs", "edit_targets"]
for name in names:
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype)

p = np.asarray(W["edit_inputs"], dtype=np.float64)
t = np.asarray(W["edit_targets"], dtype=np.float64)
assert p.shape == (16, 11) and t.shape == (16, 1)
assert np.all((p == 0) | (p == 1))
assert np.unique(p, axis=0).shape[0] == 16
np.save("/work/edit_inputs.npy", p)
np.savez("/work/supplied.npz", **{name: np.asarray(W[name]) for name in names})
print("Edit points are Boolean and distinct.")
print("edit_targets:", t.ravel().tolist())
