# WHY: Inspect weight statistics and relabel groups to guide a weight-only repair.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=140)
A = np.asarray(W["fc1_w"], dtype=np.float64)
a = np.asarray(W["fc1_b"], dtype=np.float64)
B = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
M = np.asarray(W["mislabel_matrix"])
targets = np.flatnonzero(M.sum(axis=0) > 1)
sources = np.array([j for j in range(12) if j not in targets])
groups = [np.flatnonzero(M[:, t]) for t in targets]
print("Targets:", targets, "Mislabelled rows:", sources, "Groups:", groups)
print("fc1 row-mean percentiles:", np.percentile(A.mean(axis=1), [0,10,25,50,75,90,100]))
print("fc1 bias percentiles:", np.percentile(a, [0,10,25,50,75,90,100]))
print("fc1 Frobenius norm:", np.linalg.norm(A),
      "row-constant component norm:", np.sqrt(128)*np.linalg.norm(A.mean(axis=1)))
print("fc1 row mean / bias correlation:", np.corrcoef(A.mean(axis=1), a)[0,1])
print("fc2 columns: row mean, centered-row norm, row norm, bias")
print(np.column_stack([B.mean(axis=1),
                       np.linalg.norm(B-B.mean(axis=1,keepdims=True),axis=1),
                       np.linalg.norm(B,axis=1), b]))
print("fc2 singular values:", np.linalg.svd(B,compute_uv=False))
print("fc2 row cosine similarities:")
print(B @ B.T / np.outer(np.linalg.norm(B,axis=1),np.linalg.norm(B,axis=1)))
print("Mean mislabelled row: norm, mean, centered norm",
      np.linalg.norm(B[sources].mean(axis=0)),
      B[sources].mean(),
      np.linalg.norm(B[sources].mean(axis=0)-B[sources].mean()))
