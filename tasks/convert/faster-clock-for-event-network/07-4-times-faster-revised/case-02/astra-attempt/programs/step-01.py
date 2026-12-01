# WHY: Inspect the supplied weight tensors and initial state; no network is run.
import numpy as np
print("W container type:", type(W))
for name in ["W", "b", "V", "c", "h0", "width_budget", "rate", "check_steps"]:
    a = W[name]
    print(name, a.shape)
    print(np.array2string(a, precision=17, suppress_small=False, max_line_width=220))
