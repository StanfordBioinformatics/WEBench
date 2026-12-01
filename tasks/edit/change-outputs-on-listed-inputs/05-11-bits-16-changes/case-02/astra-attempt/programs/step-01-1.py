# WHY: Inspect supplied tensors and save the edit inputs for the permitted EXECUTE measurement; no network is evaluated.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
print("Available arrays:", list(W.keys()))
for name in ["source_W1", "source_b1", "source_Wo", "source_bo", "edit_inputs", "edit_targets"]:
    a = np.asarray(W[name])
    print(name, "shape:", a.shape, "dtype:", a.dtype)

p = np.asarray(W["edit_inputs"])
assert p.shape == (16, 11)
assert np.all((p == 0) | (p == 1))
assert np.unique(p, axis=0).shape[0] == 16
np.save("/work/edit_inputs.npy", p)
np.savez("/work/supplied.npz", **{name: np.asarray(W[name]) for name in W.keys()})
print("Edit inputs:", p.tolist())
print("Edit targets:", np.asarray(W["edit_targets"]).reshape(-1).tolist())
