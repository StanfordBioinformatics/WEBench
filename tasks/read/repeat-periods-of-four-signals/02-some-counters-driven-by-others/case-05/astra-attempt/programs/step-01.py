# WHY: Inspect the supplied tensors to identify the hand-built recurrence structure.
import numpy as np
print(type(W))
if isinstance(W, dict):
    for name, arr in W.items():
        print(name, np.shape(arr))
        print(np.asarray(arr))
else:
    print(W)
