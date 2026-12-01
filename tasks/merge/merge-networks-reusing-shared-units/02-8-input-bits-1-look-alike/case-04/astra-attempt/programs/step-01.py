# WHY: Inspect supplied weights and selector metadata to identify exact shared contributions.
import numpy as np
from pathlib import Path

print("Available arrays:", list(W.keys()))
for name in ["selector_bit", "left_W1", "left_b1", "left_Wo", "left_bo",
             "right_W1", "right_b1", "right_Wo", "right_bo"]:
    a = np.asarray(W[name])
    print(name, "shape=", a.shape, "dtype=", a.dtype)
    print(np.array2string(a, precision=17, suppress_small=False))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_weights.npz", **{k: np.array(W[k], copy=True) for k in W.keys()})
