# WHY: Inspect supplied weights and constraints; this does not evaluate the network.
import numpy as np
print("keys:", list(W.keys()))
np.set_printoptions(precision=15, linewidth=180, suppress=True)
for name in ("W1", "b1", "W2", "b2", "W3", "b3", "out_scale", "weight_bound", "hidden_widths"):
    print(name, np.asarray(W[name]))
