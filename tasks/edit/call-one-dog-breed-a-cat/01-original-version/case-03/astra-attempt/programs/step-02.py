# WHY: Analyze head and late-trunk parameter geometry without computing activations.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
S = np.load("/work/source_weights.npz")
A = S["fc1_w"]; b = S["fc1_b"]
d = S["fc2_w"][1] - S["fc2_w"][0]
B = np.column_stack((A, b))
for key in ["fc1_w", "conv6_w", "conv5_w"]:
    M = S[key].reshape(S[key].shape[0], -1)
    sv = np.linalg.svd(M, compute_uv=False)
    print(key, "singular values:", np.round(sv[:32], 3))
print("d range", d.min(), d.max(), "positive", (d>0).sum())
print("head rows: index, dog-cat coefficient, bias, weight norm, row sum")
for i in np.argsort(d):
    print(i, *np.round([d[i], b[i], np.linalg.norm(A[i]), A[i].sum()], 4))
C = A / np.linalg.norm(A, axis=1, keepdims=True)
print("cosine to mean dog/cat row")
for sign in [1,-1]:
    inds=np.flatnonzero(d*sign>0.1)
    av=np.average(A[inds], axis=0, weights=abs(d[inds]))
    print(sign, "rows", len(inds), "norm", np.linalg.norm(av),
          "cosine quantiles", np.round(np.quantile(C[inds]@av/np.linalg.norm(av),[0,.1,.5,.9,1]),3))
q=S["attn_q"]; F=S["conv6_w"].reshape(128,-1)
print("feature summaries: index, linear margin weight, q, conv6 bias/norm")
v = d @ A
for j in np.argsort(v):
    print(j, *np.round([v[j],q[j],S["conv6_b"][j],np.linalg.norm(F[j])],4))
