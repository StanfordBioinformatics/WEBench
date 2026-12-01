# WHY: Inspect the supplied weight tensors, architecture, and input domain.
import numpy as np
print("keys", list(W.keys()))
for k in ["box_lo","box_hi","layer_type","layer_tied","layer_width","head_type"]:
    print(k, W[k])
np.set_printoptions(linewidth=180, precision=8, suppress=True)
for k in ["src_W1","src_b1","src_W2","src_b2","src_W3","src_b3","src_V","src_c"]:
    print(k, W[k])
np.savez("/work/source_copy.npz", **{k:W[k] for k in W.keys()})
