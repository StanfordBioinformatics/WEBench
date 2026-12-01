# WHY: Inspect the supplied weight arrays to derive an analytic compression.
import numpy as np
print(type(W))
for name in ("W", "b", "V", "c", "h0", "width_budget", "rate", "check_steps"):
    a = W[name]
    print(name, np.shape(a))
    print(a)
