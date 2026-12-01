# WHY: Inspect only the supplied weights and architecture to design an algebraic conversion.
import numpy as np
np.set_printoptions(precision=10, linewidth=160, suppress=True)
for name in ["src_W1", "src_b1", "src_W2", "src_b2", "src_V", "src_c",
             "box_lo", "box_hi", "layer_type", "layer_tied", "layer_width", "head_type"]:
    print(name, "\n", W[name])
np.savez("/work/source_weights.npz", **{k: W[k] for k in
    ["src_W1", "src_b1", "src_W2", "src_b2", "src_V", "src_c",
     "box_lo", "box_hi", "layer_type", "layer_tied", "layer_width", "head_type"]})
