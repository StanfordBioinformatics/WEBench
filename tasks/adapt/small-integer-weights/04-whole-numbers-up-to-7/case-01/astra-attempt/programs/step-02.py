# WHY: Inspect only the supplied weight tensors to identify algebraic gauge transformations.
import numpy as np
np.set_printoptions(precision=12, suppress=True, linewidth=180)
names = ["W1", "b1", "W2", "b2", "W3", "b3", "out_scale", "weight_bound", "hidden_widths"]
for name in names:
    print(name)
    print(W[name])
np.savez("/work/source_weights.npz", **{k: W[k] for k in names})
