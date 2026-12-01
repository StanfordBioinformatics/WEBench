# WHY: Inspect the supplied weights to design an algebraic merge.
import numpy as np
print("Available arrays:", list(W.keys()))
for name in W:
    print(name, np.asarray(W[name]).shape)
    print(np.asarray(W[name]))
