# WHY: Inspect only supplied weights and domain bounds, without evaluating either network.
import numpy as np
np.set_printoptions(linewidth=180, precision=10, suppress=True)
print("keys", list(W.keys()))
for name in ["box_lo","box_hi","layer_type","layer_tied","layer_width","head_type",
             "src_W1","src_b1","src_W2","src_b2","src_W3","src_b3","src_V","src_c"]:
    print(name, np.asarray(W[name]).shape)
    print(np.asarray(W[name]))
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W.keys()})
