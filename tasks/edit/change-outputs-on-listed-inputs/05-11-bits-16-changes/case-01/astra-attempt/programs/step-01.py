# WHY: Inspect supplied tensors and prepare edit inputs for EXECUTE; no network is evaluated.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
names = ["source_W1", "source_b1", "source_Wo", "source_bo",
         "edit_inputs", "edit_targets"]
data = {name: np.asarray(W[name]) for name in names}
for name, a in data.items():
    print(name, "shape=", a.shape, "dtype=", a.dtype,
          "max_abs=", float(np.max(np.abs(a))))

x = data["edit_inputs"]
assert x.shape == (16, 11)
assert np.all((x == 0) | (x == 1))
assert np.unique(x, axis=0).shape[0] == 16
assert data["edit_targets"].shape == (16, 1)

np.save("/work/edit_inputs.npy", x.astype(np.float64))
np.savez("/work/design_data.npz", **data)
print("Prepared 16 distinct Boolean edit inputs.")
