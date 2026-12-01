# WHY: Inspect weight statistics and output-head geometry; this uses only the supplied weights.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("Arrays:", list(W.keys()))
for k, a in W.items():
    a = np.asarray(a)
    print(k, a.shape, "min/max", np.round([a.min(), a.max()], 5),
          "mean/std", np.round([a.mean(), a.std()], 5),
          "norm", round(float(np.linalg.norm(a)), 4))
F = np.asarray(W["fc2_w"])
print("fc2 bias:", W["fc2_b"])
print("fc2 row norms:", np.linalg.norm(F, axis=1))
print("fc2 row correlations:\n", np.round(np.corrcoef(F), 3))
print("fc1 bias:", np.round(W["fc1_b"], 3))
print("attn_q:", np.round(W["attn_q"], 3))
np.savez("/work/weight_copy.npz", **{k: np.asarray(v) for k,v in W.items()})
