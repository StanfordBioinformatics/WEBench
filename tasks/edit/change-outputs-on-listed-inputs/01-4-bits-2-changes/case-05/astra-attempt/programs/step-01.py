# WHY: Inspect the supplied weights and edit specification without evaluating a network.
import numpy as np
for name in ("source_W1", "source_b1", "source_Wo", "source_bo",
             "edit_inputs", "edit_targets"):
    a = np.asarray(W[name])
    print(name, "shape:", a.shape, "dtype:", a.dtype)
    print(a)
