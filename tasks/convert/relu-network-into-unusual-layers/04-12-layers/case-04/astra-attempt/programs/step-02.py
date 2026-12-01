# WHY: Inspect supplied weights, box, and architecture; no network evaluation.
import numpy as np
names = ["box_lo","box_hi","layer_type","layer_tied","layer_width","head_type",
         "src_W1","src_b1","src_W2","src_b2","src_V","src_c"]
for name in names:
    print(name)
    print(np.asarray(W[name]))
np.savez("/work/source_arrays.npz", **{name: np.asarray(W[name]) for name in names})
