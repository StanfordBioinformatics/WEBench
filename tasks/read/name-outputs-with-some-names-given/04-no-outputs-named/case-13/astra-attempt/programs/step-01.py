# WHY: Inspect supplied arrays and output-weight geometry without computing network activations.
import numpy as np
from scipy.spatial.distance import pdist, squareform
print("Arrays:", sorted(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", float(a.min()), float(a.max()),
          "mean", float(a.mean()), "std", float(a.std()))
F = np.asarray(W["fc2_w"])
print("known_units", W["known_units"])
print("fc2_b", np.round(W["fc2_b"],4))
print("row norms", np.round(np.linalg.norm(F, axis=1),4))
C = np.corrcoef(F)
print("fc2 correlations\n", np.round(C,3))
np.savez("/work/weight_summaries.npz", fc2_corr=C)
