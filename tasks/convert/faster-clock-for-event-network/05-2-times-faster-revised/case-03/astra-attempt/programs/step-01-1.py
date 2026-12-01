# WHY: Inspect the supplied weights and constants to derive an analytic re-clocking design.
import numpy as np
print("Available arrays:", list(W.keys()))
np.set_printoptions(linewidth=220, precision=12, suppress=True)
for name in ("W", "b", "V", "c", "h0", "width_budget", "rate", "check_steps"):
    print(name, np.asarray(W[name]).shape)
    print(np.asarray(W[name]))
