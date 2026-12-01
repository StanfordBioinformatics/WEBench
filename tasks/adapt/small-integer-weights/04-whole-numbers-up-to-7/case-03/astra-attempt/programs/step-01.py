# WHY: Inspect only supplied weight tensors to identify reversible integer gauges and redundant units.
import numpy as np
np.set_printoptions(precision=12, suppress=True, linewidth=180)
print("W type:", type(W))
for name in ["W1", "b1", "W2", "b2", "W3", "b3", "out_scale", "weight_bound", "hidden_widths"]:
    a = np.asarray(W[name])
    print(name, a.shape)
    print(a)
np.savez("/work/source_weights.npz", **{name: np.asarray(W[name]) for name in
    ["W1", "b1", "W2", "b2", "W3", "b3", "out_scale", "weight_bound", "hidden_widths"]})
