# WHY: Compare output-head weights and named anchors without computing network activations.
import numpy as np
from scipy.spatial.distance import cdist

print(type(W))
print(list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()))
F = np.asarray(W["fc2_w"])
E = F @ np.asarray(W["fc1_w"])
np.set_printoptions(precision=3, suppress=True, linewidth=180)
print("known_units", W["known_units"])
print("fc2 cosine\n", 1-cdist(F, F, "cosine"))
print("centered fc2 cosine\n", 1-cdist(F-F.mean(0), F-F.mean(0), "cosine"))
print("head-product cosine\n", 1-cdist(E, E, "cosine"))
np.savez("/work/weights_copy.npz", **{k: np.asarray(W[k]) for k in W})
