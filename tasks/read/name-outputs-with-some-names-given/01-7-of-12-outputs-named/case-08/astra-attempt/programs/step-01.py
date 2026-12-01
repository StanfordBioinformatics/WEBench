# WHY: Inspect supplied labels and compare output weight rows without running the network.
import numpy as np
from scipy.spatial.distance import cdist
np.set_printoptions(precision=3, suppress=True, linewidth=180)
print("Arrays:", [(k, v.shape) for k, v in W.items()])
known = np.asarray(W["known_units"], dtype=int)
print("known_units:", known)
A = np.asarray(W["fc2_w"])
B = np.asarray(W["fc1_w"])
def cos(X):
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-20)
    return X @ X.T
print("fc2 bias:", W["fc2_b"])
print("fc2 row norms:", np.linalg.norm(A, axis=1))
print("fc2 cosine:\n", cos(A))
print("fc2@fc1 cosine:\n", cos(A@B))
print("fc1 bias range:", np.quantile(W["fc1_b"], [0,.1,.5,.9,1]))
np.savez("/work/initial_statistics.npz", fc2_cos=cos(A), head_product_cos=cos(A@B))
