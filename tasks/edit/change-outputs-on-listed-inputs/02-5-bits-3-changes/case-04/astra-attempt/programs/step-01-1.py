# WHY: Inspect the supplied edit specification and save it without evaluating any network.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
names = ["source_W1", "source_b1", "source_Wo", "source_bo",
         "edit_inputs", "edit_targets"]
data = {name: np.asarray(W[name]) for name in names}
for name, array in data.items():
    print(name, array.shape, array.dtype)
print("edit_inputs:", data["edit_inputs"].tolist())
print("edit_targets:", data["edit_targets"].tolist())

np.savez("/work/patch_data.npz", **data)
np.save("/work/edit_inputs.npy", data["edit_inputs"])
