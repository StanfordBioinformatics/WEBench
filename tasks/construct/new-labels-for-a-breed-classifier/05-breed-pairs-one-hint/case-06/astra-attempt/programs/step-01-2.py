# WHY: Inspect the supplied weights and pairwise head geometry to design a weight-only class merger.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in ["fc1_w", "fc1_b", "fc2_w", "fc2_b"]:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", a.min(), a.max(),
          "mean", a.mean(), "std", a.std())
A = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
pairs = np.array([[10,11],[5,6],[14,19],[15,17],[3,4],[0,1],[16,18],[8,9],[12,13],[2,7]])
print("biases", b)
print("row norms", np.linalg.norm(A,axis=1))
C = np.corrcoef(A)
for i,j in pairs:
    print("pair", i,j,"correlation", C[i,j], "difference norm", np.linalg.norm(A[i]-A[j]))
print("correlations\n",np.round(C,2))
print("column mean range", A.mean(axis=0).min(), A.mean(axis=0).max())
print("fc1 zero rows",np.flatnonzero(np.all(np.asarray(W["fc1_w"])==0,axis=1)))
