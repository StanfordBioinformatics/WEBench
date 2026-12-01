# WHY: Inspect named units and classifier-row similarities to find weight-space relationships.
import numpy as np
from scipy.spatial.distance import cdist
np.set_printoptions(precision=3, suppress=True, linewidth=180)
print("known_units:", W["known_units"])
A = np.asarray(W["fc2_w"])
B = np.asarray(W["fc1_w"])
def cosine(X):
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    return X @ X.T
for name, X in [("fc2", A), ("fc2 centered", A-A.mean(axis=0)),
                ("fc2 @ fc1", A@B),
                ("centered fc2 @ fc1", (A-A.mean(axis=0))@B)]:
    print("\n", name, "norms:", np.linalg.norm(X,axis=1))
    print(cosine(X))
print("\nfc2 biases:", W["fc2_b"])
for k in W:
    x = np.asarray(W[k])
    print(k, x.shape, "min", x.min(), "max", x.max(), "mean", x.mean(), "std", x.std())
