# WHY: Preserve the supplied arrays and prepare the edit inputs for EXECUTE; no network is evaluated.
import numpy as np

names = ["source_W1", "source_b1", "source_Wo", "source_bo",
         "edit_inputs", "edit_targets"]
data = {name: np.array(W[name], copy=True) for name in names}
np.savez("/work/source_edit_data.npz", **data)
np.save("/work/edit_inputs.npy", data["edit_inputs"])

for name, value in data.items():
    print(name, value.shape, value.dtype)
v = data["edit_inputs"]
assert np.all((v == 0) | (v == 1))
assert np.unique(v, axis=0).shape[0] == 16
print("Edit inputs are binary and distinct.")
print("Targets:", data["edit_targets"].ravel().tolist())
print("Maximum absolute source parameters:",
      {name: float(np.max(np.abs(data[name]))) for name in names[:4]})
