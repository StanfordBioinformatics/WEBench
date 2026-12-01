# WHY: Inspect the supplied weights and architecture; this does not evaluate either network.
import numpy as np
print(type(W))
for name in ["src_W1","src_b1","src_W2","src_b2","src_V","src_c",
             "box_lo","box_hi","layer_type","layer_tied","layer_width","head_type"]:
    print(name, np.asarray(W[name]).shape)
    print(np.asarray(W[name]))
np.savez("/work/source_arrays.npz", **{name: np.asarray(W[name]) for name in
    ["src_W1","src_b1","src_W2","src_b2","src_V","src_c","box_lo","box_hi",
     "layer_type","layer_tied","layer_width","head_type"]})
