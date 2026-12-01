# WHY: Read the supplied weights and architecture; this does not evaluate either network.
import numpy as np
np.set_printoptions(precision=15, linewidth=180, suppress=True)
print("keys:", list(W.keys()))
for name in ["src_W1", "src_b1", "src_W2", "src_b2", "src_V", "src_c",
             "box_lo", "box_hi", "layer_type", "layer_tied", "layer_width", "head_type"]:
    print(name, np.asarray(W[name]).shape)
    print(W[name])
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W.keys()})
