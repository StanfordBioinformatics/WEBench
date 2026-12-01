# WHY: Inspect source parameters and metadata to identify algebraic integer-gauge transformations.
import numpy as np
np.set_printoptions(precision=12, suppress=True, linewidth=180)
print("W type:", type(W))
for k in ["W1","b1","W2","b2","W3","b3","out_scale","weight_bound","hidden_widths"]:
    print(k, np.asarray(W[k]).shape)
    print(np.asarray(W[k]))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in
    ["W1","b1","W2","b2","W3","b3","out_scale","weight_bound","hidden_widths"]})
