# WHY: Inspect the supplied weights, architecture, and box for an analytic construction.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("W type:", type(W))
for k in ["src_W1","src_b1","src_W2","src_b2","src_V","src_c",
          "box_lo","box_hi","layer_type","layer_tied","layer_width","head_type"]:
    a = np.asarray(W[k])
    print(k, a.shape)
    print(a)
np.savez("/work/source_arrays.npz", **{k:np.asarray(W[k]) for k in W.keys()})
