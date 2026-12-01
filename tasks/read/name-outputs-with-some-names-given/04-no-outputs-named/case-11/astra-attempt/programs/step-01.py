# WHY: Inspect supplied arrays and compare classifier rows using weights only.
import numpy as np
from scipy.spatial.distance import pdist, squareform
print("Arrays:", sorted(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (a.min(), a.max()), "mean/std", (a.mean(), a.std()))
print("known_units:", W["known_units"])
print("breed public indices:", np.argmax(W["names_onehot"], axis=1))
F = np.asarray(W["fc2_w"])
C = F-F.mean(axis=0,keepdims=True)
sim = C@C.T/np.outer(np.linalg.norm(C,axis=1),np.linalg.norm(C,axis=1))
np.set_printoptions(precision=3, suppress=True, linewidth=180)
print("Classifier cosine similarities:\n", sim)
print("Classifier biases:", W["fc2_b"])
print("Classifier row norms:", np.linalg.norm(F,axis=1))
