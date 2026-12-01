# WHY: Inspect the supplied weights and output-head geometry without running the network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", np.round([a.min(), a.max()], 4),
          "mean/std", np.round([a.mean(), a.std()], 5))
v = np.asarray(W["fc2_w"])
print("fc2 biases:", W["fc2_b"])
print("fc2 row norms:", np.linalg.norm(v, axis=1))
print("fc2 cosine:\n", np.round(v @ v.T / np.outer(np.linalg.norm(v,axis=1),np.linalg.norm(v,axis=1)),3))
print("fc1 biases:", np.round(W["fc1_b"],3))
np.savez("/work/weight_copy.npz", **{k: np.asarray(W[k]) for k in W})
