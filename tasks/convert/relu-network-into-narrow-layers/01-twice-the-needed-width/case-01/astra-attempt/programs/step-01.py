# WHY: Inspect the supplied weights and architecture to design an algebraic conversion.
import numpy as np
np.set_printoptions(linewidth=180, precision=12, suppress=True)
print("keys", list(W.keys()))
for name in ["box_lo","box_hi","layer_type","layer_tied","layer_width","head_type",
             "src_W1","src_b1","src_W2","src_b2","src_V","src_c"]:
    print(name, np.asarray(W[name]))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W.keys()})
