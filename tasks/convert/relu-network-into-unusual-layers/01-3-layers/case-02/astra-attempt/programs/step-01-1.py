# WHY: Inspect supplied weights and architecture to derive an algebraic conversion.
import numpy as np
print(type(W))
for name in ["box_lo", "box_hi", "layer_type", "layer_tied", "layer_width", "head_type",
             "src_W1", "src_b1", "src_W2", "src_b2", "src_V", "src_c"]:
    print(name, np.asarray(W[name]).shape)
    print(np.asarray(W[name]))
np.savez("/work/source_arrays.npz", **{k:np.asarray(W[k]) for k in [
    "box_lo", "box_hi", "layer_type", "layer_tied", "layer_width", "head_type",
    "src_W1", "src_b1", "src_W2", "src_b2", "src_V", "src_c"]})
