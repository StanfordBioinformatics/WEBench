# WHY: weights-only inspection: shapes, named units, similarity structure of fc2 rows (which units are look-alike groups)
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
print(type(W))
for k in W:
    print(k, np.asarray(W[k]).shape)
ku = np.asarray(W['known_units']); print('known_units', ku)
print('names idx in 30-list', np.asarray(W['names_onehot']).argmax(1))
F = np.asarray(W['fc2_w'], dtype=np.float64); b = np.asarray(W['fc2_b'], dtype=np.float64)
print('fc2_b', b)
print('fc2 row norms', np.linalg.norm(F, axis=1))
def cosm(A):
    n = np.linalg.norm(A, axis=1)
    return A @ A.T / np.outer(n, n)
print('raw cos fc2 rows'); print(cosm(F))
Fc = F - F.mean(0, keepdims=True)
C = cosm(Fc)
print('centered cos fc2 rows'); print(C)
# through fc1 (linear skeleton of the head, weights only)
M = F @ np.asarray(W['fc1_w'], dtype=np.float64)
Mc = M - M.mean(0, keepdims=True)
C2 = cosm(Mc)
print('centered cos of fc2@fc1 rows'); print(C2)
# nearest neighbours per unit
for u in range(12):
    o = np.argsort(-C[u]); o2 = np.argsort(-C2[u])
    print(u, 'known', ku[u], 'nn(fc2):', [(int(v), round(float(C[u, v]), 2)) for v in o[1:5]], ' nn(fc2@fc1):', [(int(v), round(float(C2[u, v]), 2)) for v in o2[1:5]])
# hierarchical clustering
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
for name, CC in [('fc2', C), ('fc2fc1', C2)]:
    D = 1 - CC
    iu = np.triu_indices(12, 1)
    Z = linkage(D[iu], 'average')
    print(name, 'linkage'); print(Z)
    for k in (2, 3, 4, 5, 6):
        print(k, fcluster(Z, k, 'maxclust'))
# fc1 stats
f1 = np.asarray(W['fc1_w']); print('fc1_b stats', np.asarray(W['fc1_b']).min(), np.asarray(W['fc1_b']).max(), np.asarray(W['fc1_b']).mean())
print('attn_q stats', np.asarray(W['attn_q']).min(), np.asarray(W['attn_q']).max(), np.linalg.norm(np.asarray(W['attn_q'])))
