# WHY: Inspect the supplied edit specification and save its inputs for EXECUTE; no network is evaluated.
import numpy as np
import os
os.makedirs("/work", exist_ok=True)
for name in ("source_W1", "source_b1", "source_Wo", "source_bo", "edit_inputs", "edit_targets"):
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype)
edits = np.asarray(W["edit_inputs"], dtype=np.float64)
targets = np.asarray(W["edit_targets"], dtype=np.float64)
print("edit_inputs =", edits.tolist())
print("edit_targets =", targets.tolist())
print("distinct edit inputs =", np.unique(edits, axis=0).shape[0])
np.save("/work/edit_inputs.npy", edits)
