# WHY: Inspect supplied arrays and compare output-head weights without evaluating any network inputs.
import numpy as np
from pathlib import Path
np.set_printoptions(precision=4, suppress=True, linewidth=160)
print("arrays")
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "mean", a.mean(), "std", a.std(), "minmax", (a.min(), a.max()))
F = np.asarray(W["fc2_w"])
print("fc2 biases", W["fc2_b"])
print("fc2 row norms", np.linalg.norm(F, axis=1))
print("fc2 cosines\n", (F @ F.T)/np.outer(np.linalg.norm(F,axis=1), np.linalg.norm(F,axis=1)))
F = F-F.mean(axis=0)
print("centered fc2 gram\n", F@F.T)
print("fc1 singular values", np.linalg.svd(W["fc1_w"], compute_uv=False)[::8])
Path("/work").mkdir(exist_ok=True)
np.savez("/work/weights_copy.npz", **{k:np.asarray(W[k]) for k in W})
