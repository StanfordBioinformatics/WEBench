# WHY: Inspect supplied weights and scales to design an analytic ReLU repair; no network is run.
import numpy as np
print("keys", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", (float(np.min(a)), float(np.max(a))))
    print(a)
