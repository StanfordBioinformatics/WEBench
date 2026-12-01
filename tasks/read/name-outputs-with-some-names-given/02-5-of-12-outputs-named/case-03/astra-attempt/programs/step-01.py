# WHY: Inspect the supplied arrays and compare output-head weights; no network inputs or activations are computed.
import numpy as np
from scipy.spatial.distance import cdist
print("Arrays:", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range", float(a.min()), float(a.max()), "norm", float(np.linalg.norm(a)))
F=np.asarray(W["fc2_w"])
B=np.asarray(W["fc2_b"])
print("known_units:", W["known_units"])
C=1-cdist(F,F,metric="cosine")
print("Head cosine similarities:\n", np.round(C,3))
print("Head row norms:",np.round(np.linalg.norm(F,axis=1),4))
print("Head biases:",np.round(B,4))
np.savez("/work/initial_stats.npz", head_cos=C)
