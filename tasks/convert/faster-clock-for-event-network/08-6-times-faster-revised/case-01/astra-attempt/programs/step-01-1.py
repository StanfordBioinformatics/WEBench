# WHY: Inspect the supplied arrays and their structure; this does not evaluate a network.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for k in W.keys():
        print(k, np.asarray(W[k]).shape)
else:
    print(repr(W))
