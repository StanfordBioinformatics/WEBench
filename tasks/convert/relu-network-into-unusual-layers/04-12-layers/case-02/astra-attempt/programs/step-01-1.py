# WHY: Inspect supplied weights and architecture; no network evaluations.
import numpy as np
from pathlib import Path
print("W type:", type(W))
for name in ["src_W1","src_b1","src_W2","src_b2","src_V","src_c","box_lo","box_hi","layer_type","layer_tied","layer_width","head_type"]:
    a=np.asarray(W[name])
    print(name, a.shape)
    print(a)
np.savez("/work/source_weights.npz", **{name:np.asarray(W[name]) for name in ["src_W1","src_b1","src_W2","src_b2","src_V","src_c","box_lo","box_hi","layer_type","layer_tied","layer_width","head_type"]})
