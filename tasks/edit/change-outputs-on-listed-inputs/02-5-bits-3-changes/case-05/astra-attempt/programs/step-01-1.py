# WHY: Read the supplied arrays and prepare edit inputs for EXECUTE; no network is evaluated.
import numpy as np

names = ("source_W1", "source_b1", "source_Wo", "source_bo",
         "edit_inputs", "edit_targets")
np.savez("/work/supplied_arrays.npz", **{name: np.asarray(W[name]) for name in names})
np.save("/work/edit_inputs.npy", np.asarray(W["edit_inputs"], dtype=np.float64))

print("edit_inputs:", np.asarray(W["edit_inputs"]).tolist())
print("edit_targets:", np.asarray(W["edit_targets"]).tolist())
print("shapes:", {name: np.asarray(W[name]).shape for name in names})
