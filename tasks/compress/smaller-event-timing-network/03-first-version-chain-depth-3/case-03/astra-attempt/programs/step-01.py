# WHY: Inspect the supplied weight arrays and metadata; this does not run the network.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for k in W.keys():
        print(k, np.asarray(W[k]).shape)
    np.set_printoptions(linewidth=240, suppress=True)
    for k in ["W", "b", "V", "c", "h0", "width_budget", "rate", "check_steps"]:
        print(k, "\n", W[k])
else:
    print(W)
