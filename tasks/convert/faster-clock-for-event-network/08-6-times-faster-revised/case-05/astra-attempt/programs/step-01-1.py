# WHY: Inspect the supplied weights and constants to derive an analytic reclocking design.
import numpy as np
from collections.abc import Mapping
print(type(W))
if isinstance(W, Mapping):
    print(list(W.keys()))
    for name in ["W", "b", "V", "c", "h0", "width_budget", "rate", "check_steps"]:
        print(name, np.asarray(W[name]))
else:
    print(W)
print("work files:")
import os
print(os.listdir("/work"))
