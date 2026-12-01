# WHY: Inspect the supplied tensors and their exact entries to identify the hand-built recurrence.
import numpy as np
print("W container type:", type(W))
if isinstance(W, dict):
    print("keys:", list(W))
    for name, a in W.items():
        print(name, np.shape(a))
    for name in ("W", "b", "V", "c", "h0"):
        a = np.asarray(W[name])
        print("\n", name)
        if a.ndim == 2:
            for i, row in enumerate(a):
                print(i, [(int(k), float(row[k])) for k in np.flatnonzero(row)])
        else:
            print(a.tolist())
else:
    print(W)
