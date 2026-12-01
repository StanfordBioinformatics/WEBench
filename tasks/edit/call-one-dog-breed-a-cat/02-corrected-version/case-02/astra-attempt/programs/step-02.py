# WHY: Analyze head and final-convolution weight similarities, without using any inputs or activations.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
W = np.load("/work/weights_copy.npz")
A, b = W["fc1_w"], W["fc1_b"]
d = W["fc2_w"][1] - W["fc2_w"][0]
K = W["conv6_w"].reshape(128, -1)
Kn = K / np.linalg.norm(K, axis=1, keepdims=True)
An = A / np.linalg.norm(A, axis=1, keepdims=True)
print("conv6 singular values", np.round(np.linalg.svd(K, compute_uv=False)[:40], 3))
print("conv6 row norms", np.round(np.linalg.norm(K, axis=1), 3))
print("conv6 bias", np.round(W["conv6_b"], 3))
print("attn", np.round(W["attn_q"], 3))
e = A.T @ d
print("linear head direction", np.round(e, 3))
for sign, label in [(1, "dog"),(-1, "cat")]:
    ids = np.flatnonzero(sign*d > 0.2)
    z = linkage(An[ids], method="ward")
    grp = fcluster(z, 8 if sign == 1 else 4, criterion="maxclust")
    print(label, "groups")
    for j in np.unique(grp):
        ii = ids[grp == j]
        v = np.average(A[ii], axis=0, weights=np.abs(d[ii]))
        print(" members", ii, "fc2", np.round(d[ii],2))
        print(" positive", [(int(t), round(float(v[t]),3)) for t in np.argsort(v)[-12:][::-1]])
        print(" negative", [(int(t), round(float(v[t]),3)) for t in np.argsort(v)[:8]])
groups = fcluster(linkage(Kn, method="ward"), 17, criterion="maxclust")
print("conv6 weight clusters")
for j in np.unique(groups):
    ii = np.flatnonzero(groups==j)
    print(j, ii, "head", np.round(e[ii],2))
np.savez("/work/geometry.npz", head_direction=e, conv6_groups=groups)
