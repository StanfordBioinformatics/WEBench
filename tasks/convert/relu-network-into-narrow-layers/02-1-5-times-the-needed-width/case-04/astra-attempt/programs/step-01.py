# WHY: Inspect the supplied weights and architecture to derive an algebraic conversion.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("keys", list(W.keys()))
for name in ["box_lo", "box_hi", "layer_type", "layer_tied", "layer_width", "head_type",
             "src_W1", "src_b1", "src_W2", "src_b2", "src_W3", "src_b3", "src_V", "src_c"]:
    a = np.asarray(W[name])
    print(name, a.shape)
    print(a)
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W.keys()})
