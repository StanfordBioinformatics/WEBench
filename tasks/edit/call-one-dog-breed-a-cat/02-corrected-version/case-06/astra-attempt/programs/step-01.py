# WHY: Inspect supplied tensor metadata and weight-only statistics to guide a permitted structural edit.
import numpy as np
from pathlib import Path
print(type(W))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", float(a.min()), float(a.max()),
          "mean", float(a.mean()), "std", float(a.std()))
print("edit_spec:", W["edit_spec"], "cand_onehot:", W["cand_onehot"])
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})
