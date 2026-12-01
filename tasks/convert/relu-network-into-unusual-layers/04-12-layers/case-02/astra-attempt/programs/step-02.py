# WHY: Inspect supplied weights and architecture; no network evaluations.
import numpy as np
names = ["src_W1","src_b1","src_W2","src_b2","src_V","src_c",
         "box_lo","box_hi","layer_type","layer_tied","layer_width","head_type"]
for name in names:
    a = np.asarray(W[name])
    print(name, a.shape)
    print(a)
np.savez("/work/source_weights.npz", **{name: np.asarray(W[name]) for name in names})
