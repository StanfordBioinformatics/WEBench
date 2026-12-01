# WHY: Inspect the supplied tensors and save the edit inputs for authorized EXECUTE measurements.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
print("Available arrays:", list(W.keys()))
for name in ("source_W1", "source_b1", "source_Wo", "source_bo", "edit_inputs", "edit_targets"):
    a = np.asarray(W[name])
    print(name, "shape:", a.shape, "dtype:", a.dtype)
    if name.startswith("edit_"):
        print(a)
np.save("/work/edit_inputs.npy", np.asarray(W["edit_inputs"], dtype=np.float64))
