# WHY: Inspect the supplied weights and architecture to design an analytic conversion.
import numpy as np
np.set_printoptions(precision=12, linewidth=180, suppress=True)
print("Available arrays:", list(W.keys()))
for k in ["src_W1","src_b1","src_W2","src_b2","src_V","src_c",
          "box_lo","box_hi","layer_type","layer_tied","layer_width","head_type"]:
    print(k, np.asarray(W[k]).shape)
    print(np.asarray(W[k]))
np.savez("/work/source_arrays.npz", **{k:np.asarray(W[k]) for k in W.keys()})
