# WHY: Inspect the supplied arrays and output-weight geometry without running the network.
import numpy as np
from scipy.spatial.distance import pdist, squareform
print("Arrays:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()), float(a.max())),
          "mean/std", (float(a.mean()), float(a.std())))
print("known_units:", W["known_units"])
F = np.asarray(W["fc2_w"])
C = F - F.mean(axis=0, keepdims=True)
R = C @ C.T
R /= np.sqrt(np.outer(np.diag(R), np.diag(R)))
np.set_printoptions(precision=3, suppress=True, linewidth=160)
print("fc2 biases:", W["fc2_b"])
print("fc2 centered row norms:", np.linalg.norm(C, axis=1))
print("fc2 centered cosine similarities:\n", R)
np.savez("/work/weight_geometry.npz", centered_fc2=C, row_cosine=R)
