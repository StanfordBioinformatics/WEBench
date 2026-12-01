# WHY: Inspect the supplied weights and their structure without evaluating either network.
import numpy as np
import os
print("work files:", os.listdir("/work"))
print("W type:", type(W))
for name in sorted(W.keys()):
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype, "nonzero", np.count_nonzero(a),
          "range", (a.min(), a.max()), "unique", len(np.unique(a)))
np.savez("/work/weights_copy.npz", **{k: np.asarray(v) for k,v in W.items()})
