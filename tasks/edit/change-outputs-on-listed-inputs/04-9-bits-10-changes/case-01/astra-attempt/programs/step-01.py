# WHY: Preserve supplied arrays and prepare edit inputs for EXECUTE; no network is evaluated.
import numpy as np
from pathlib import Path

Path("/work").mkdir(parents=True, exist_ok=True)
names = ["source_W1", "source_b1", "source_Wo", "source_bo",
         "edit_inputs", "edit_targets"]
arrays = {name: np.array(W[name], dtype=np.float64, copy=True) for name in names}
np.savez("/work/edit_materials.npz", **arrays)
np.save("/work/edit_inputs.npy", arrays["edit_inputs"])

for name, array in arrays.items():
    print(name, array.shape, array.dtype)
assert np.all((arrays["edit_inputs"] == 0) | (arrays["edit_inputs"] == 1))
assert np.unique(arrays["edit_inputs"], axis=0).shape[0] == 10
print("Ten distinct binary edit inputs saved.")
