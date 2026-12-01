# WHY: Inspect supplied arrays and output-weight similarities to the named anchors.
import numpy as np
from scipy.spatial.distance import cdist
print("Arrays:", [(k, v.shape) for k,v in W.items()])
F = np.asarray(W["fc2_w"])
known = np.asarray(W["known_units"])
print("known_units:", known)
print("fc2 bias:", W["fc2_b"])
print("fc2 row norms:", np.linalg.norm(F,axis=1))
C = 1-cdist(F,F,"cosine")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
print("fc2 cosine:\n", C)
print("fc2 Euclidean distances:\n", cdist(F,F))
np.savez("/work/weights.npz", **W)
