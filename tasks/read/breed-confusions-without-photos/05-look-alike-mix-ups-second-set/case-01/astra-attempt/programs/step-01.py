# WHY: Inspect supplied weights and head geometry without running the network.
import numpy as np
from pathlib import Path
print(type(W), list(W.keys()))
for k, a in W.items():
    a = np.asarray(a)
    print(k, a.shape, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()))
F = np.asarray(W["fc2_w"])
print("fc2 biases", W["fc2_b"])
print("head row norms", np.linalg.norm(F, axis=1))
print("head cosine similarities\n", np.round(F @ F.T / np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1)),3))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/weight_copy.npz", **W)
