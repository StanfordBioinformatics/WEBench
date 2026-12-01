# WHY: Inspect supplied weights and output-weight relationships without computing network activations.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "mean", float(a.mean()), "sd", float(a.std()),
          "min", float(a.min()), "max", float(a.max()))
F = np.asarray(W["fc2_w"])
np.set_printoptions(precision=3, suppress=True, linewidth=150)
print("fc2 biases", W["fc2_b"])
print("fc2 cosine:\n", F @ F.T / np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1)))
print("fc1 biases", W["fc1_b"])
