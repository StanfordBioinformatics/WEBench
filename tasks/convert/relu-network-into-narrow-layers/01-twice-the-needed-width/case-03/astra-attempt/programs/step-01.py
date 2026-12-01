# WHY: Inspect the supplied weight arrays and architecture without evaluating either network.
import numpy as np
np.set_printoptions(precision=8, linewidth=180, suppress=True)
for key in ["box_lo","box_hi","layer_type","layer_tied","layer_width","head_type",
            "src_W1","src_b1","src_W2","src_b2","src_W3","src_b3","src_V","src_c"]:
    print(key, np.asarray(W[key]).shape)
    print(np.asarray(W[key]))
np.savez("/work/source_arrays.npz", **{k:np.asarray(W[k]) for k in
    ["box_lo","box_hi","layer_type","layer_tied","layer_width","head_type",
     "src_W1","src_b1","src_W2","src_b2","src_W3","src_b3","src_V","src_c"]})
