# WHY: Inspect and preserve the supplied tensors without evaluating a network.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
names = ["source_W1", "source_b1", "source_Wo", "source_bo",
         "edit_inputs", "edit_targets"]
arrays = {name: np.array(W[name], copy=True) for name in names}
np.savez("/work/provided.npz", **arrays)
np.save("/work/edit_inputs.npy", arrays["edit_inputs"])
for name in names:
    print(name, arrays[name].shape, arrays[name].dtype)
print("edit_inputs:", arrays["edit_inputs"])
print("edit_targets:", arrays["edit_targets"])
