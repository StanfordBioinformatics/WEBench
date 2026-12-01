# WHY: Inspect the supplied weights and architecture without evaluating a network.
import numpy as np
np.set_printoptions(precision=12, linewidth=180, suppress=True)
print(type(W))
for name in ["box_lo","box_hi","src_W1","src_b1","src_W2","src_b2","src_V","src_c",
             "layer_type","layer_tied","layer_width","head_type"]:
    a = np.asarray(W[name])
    print(name, a.shape)
    print(a)
np.savez("/work/source_arrays.npz", **{name:np.asarray(W[name]) for name in
    ["box_lo","box_hi","src_W1","src_b1","src_W2","src_b2","src_V","src_c"]})
