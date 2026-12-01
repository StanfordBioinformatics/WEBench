# WHY: Read the supplied tensors and save edit inputs for permitted EXECUTE measurements.
import numpy as np

names = ["source_W1", "source_b1", "source_Wo", "source_bo",
         "edit_inputs", "edit_targets"]
arrays = {name: np.asarray(W[name]) for name in names}
np.savez("/work/supplied.npz", **arrays)
np.save("/work/edit_inputs.npy", arrays["edit_inputs"])

for name, array in arrays.items():
    print(name, array.shape, array.dtype)
print("edit_inputs:", arrays["edit_inputs"].tolist())
print("edit_targets:", arrays["edit_targets"].tolist())
