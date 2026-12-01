# WHY: Inspect the supplied arrays and prepare the complete Boolean domain without evaluating a network.
import numpy as np
import itertools
import os

os.makedirs("/work", exist_ok=True)
names = ["source_W1", "source_b1", "source_Wo", "source_bo",
         "edit_inputs", "edit_targets"]
arrays = {name: np.array(W[name], copy=True) for name in names}
np.savez("/work/task_arrays.npz", **arrays)
domain = np.array(list(itertools.product([0.0, 1.0], repeat=4)), dtype=np.float64)
np.save("/work/domain.npy", domain)
for name, value in arrays.items():
    print(name, value.shape)
    print(value)
print("Domain saved:", domain.shape)
