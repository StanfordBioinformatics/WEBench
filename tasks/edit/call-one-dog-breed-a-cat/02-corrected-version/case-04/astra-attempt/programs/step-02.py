# WHY: Analyze head specialization and weight alignments; no inputs or network activations are used.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
A = np.asarray(W["fc1_w"], dtype=np.float64)
b = np.asarray(W["fc1_b"], dtype=np.float64)
d = np.asarray(W["fc2_w"][1] - W["fc2_w"][0])
norm = np.linalg.norm(A, axis=1)
An = A / norm[:, None]
v = A.T @ d
v /= np.linalg.norm(v)
align = An @ v
print("row: output-difference, row-norm, bias, sum, species-alignment")
for i in np.argsort(align):
    print(i, *np.round([d[i], norm[i], b[i], A[i].sum(), align[i]], 4))
print("head feature species direction:")
print(np.round(v, 4))
pos = np.flatnonzero(d > 0)
Z = linkage(An[pos], method="ward")
for K in [4, 8, 12]:
    labs = fcluster(Z, K, criterion="maxclust")
    print("DOG ROW CLUSTERS", K)
    for k in np.unique(labs):
        ids = pos[labs == k]
        proto = (d[ids, None] * A[ids]).sum(axis=0)
        print("ids", ids.tolist(),
              "d-norm", round(float(np.linalg.norm(d[ids])), 3),
              "global-align", round(float(proto @ v / np.linalg.norm(proto)), 3),
              "top-positive-channels", np.argsort(proto)[-10:][::-1].tolist(),
              "top-negative-channels", np.argsort(proto)[:10].tolist())
B = np.asarray(W["conv6_w"]).reshape(128, -1)
print("conv6 singular values", np.round(np.linalg.svd(B, compute_uv=False)[:30], 3))
print("head row cosine quantiles",
      np.quantile((An @ An.T)[np.triu_indices(128, 1)], [0, .1, .5, .9, 1]))
