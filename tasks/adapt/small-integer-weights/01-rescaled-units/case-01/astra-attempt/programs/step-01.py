# WHY: Inspect the supplied weight tensors to identify integer-compatible rescalings.
import numpy as np
np.set_printoptions(precision=12, linewidth=180, suppress=True)
print("W type:", type(W))
for name in ["W1","b1","W2","b2","W3","b3","out_scale","weight_bound","hidden_widths"]:
    print(name, np.asarray(W[name]).shape)
    print(W[name])
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in ["W1","b1","W2","b2","W3","b3","out_scale","weight_bound","hidden_widths"]})
