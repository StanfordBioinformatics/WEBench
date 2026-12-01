# WHY: Inspect supplied weights and architecture to design an analytic conversion.
import numpy as np
print("keys", list(W.keys()))
for k in ["box_lo","box_hi","layer_type","layer_tied","layer_width","head_type",
          "src_W1","src_b1","src_W2","src_b2","src_V","src_c"]:
    print(k, np.asarray(W[k]).shape)
    print(np.asarray(W[k]))
np.savez("/work/source_arrays.npz", **{k:np.asarray(W[k]) for k in W.keys()})
