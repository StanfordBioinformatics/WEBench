# WHY: Compare class weight geometry and weight-only backward projections.
import numpy as np
from scipy.spatial.distance import squareform, pdist
from scipy.cluster.hierarchy import linkage, leaves_list
np.set_printoptions(precision=3, suppress=True, linewidth=180)
A = np.load("/work/weights_copy.npz")
D = A["fc2_w"] - A["fc2_w"].mean(axis=0)
def cos(X):
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-15)
    return X @ X.T
P = D @ A["fc1_w"]
print("fc2 cosine:\n", cos(D))
print("fc2 @ fc1 cosine:\n", cos(P))
print("fc2 norms and bias:\n", np.c_[np.linalg.norm(D,axis=1), A["fc2_b"]])
M = {}
for i in [1,2,3,5,6]:
    M[i] = A[f"conv{i}_w"].sum(axis=(2,3))
M[4] = np.eye(96)
for gr in range(4):
    M[4][gr*24:(gr+1)*24,gr*24:(gr+1)*24] += A["conv4_w"][gr*24:(gr+1)*24].sum(axis=(2,3))
projs = {"head":P}
for kind in ["signed", "positive"]:
    T = P.copy()
    if kind=="positive":
        T=np.maximum(T,0)
    for i in [6,5,4,3,2,1]:
        T = T @ M[i]
        projs[f"{kind}_{i}"] = T.copy()
        if kind=="positive" and i>1:
            T = np.maximum(T,0)
    print(kind, "RGB weight sums:\n", T)
    print(kind, "conv1-channel direction cosine:\n", cos(projs[f"{kind}_2"]))
print("conv1 filters: RGB sums, total norm, bias")
print(np.c_[M[1], np.linalg.norm(A["conv1_w"].reshape(32,-1),axis=1), A["conv1_b"]])
np.savez("/work/projections.npz", **projs)
