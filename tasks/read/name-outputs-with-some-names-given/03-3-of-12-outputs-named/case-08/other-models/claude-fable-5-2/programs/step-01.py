# WHY: inspect the provided arrays (shapes, named units) and compute weight-only similarity structure of the 12 output rows of fc2_w (cosines, centered cosines, biases) to see cluster/group structure among units.
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
try:
    keys = list(W.keys())
except Exception as e:
    print("W access error", e)
    keys = []
print(type(W))
for k in keys:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, float(a.min()), float(a.max()), float(np.abs(a).mean()))
print("known_units", np.asarray(W['known_units']))
print("names_onehot argmax", np.asarray(W['names_onehot']).argmax(1))
fc2 = np.asarray(W['fc2_w']).astype(np.float64)
b2 = np.asarray(W['fc2_b']).astype(np.float64)
print("fc2_b", b2)
print("row norms", np.linalg.norm(fc2, axis=1))
def cosm(A):
    n = A / np.linalg.norm(A, axis=1, keepdims=True)
    return n @ n.T
print("raw cosine between unit rows:")
print(cosm(fc2))
fc2c = fc2 - fc2.mean(0, keepdims=True)
print("centered (mean row removed) cosine:")
C = cosm(fc2c)
print(C)
# hierarchical clustering on centered cosine
import scipy.cluster.hierarchy as h
D = 1 - C
iu = np.triu_indices(12, 1)
Z = h.linkage(D[iu], 'average')
print("linkage:\n", Z)
for k in (2, 3, 4, 5, 6):
    print(k, h.fcluster(Z, k, 'maxclust'))
# for each unit, sorted most similar units
for u in range(12):
    order = np.argsort(-C[u])
    print(u, [(int(v), round(float(C[u, v]), 2)) for v in order if v != u])
