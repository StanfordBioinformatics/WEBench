# WHY: Inspect weight-only statistics of the damaged head and the supplied relabelling map.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("keys", list(W.keys()))
for key in ["fc1_w", "fc1_b", "fc2_w", "fc2_b", "attn_q"]:
    a = np.asarray(W[key])
    print(key, a.shape, "min max mean std norm", a.min(), a.max(), a.mean(), a.std(), np.linalg.norm(a))
for key in ["fc1_w", "fc2_w"]:
    a = np.asarray(W[key])
    m = a.mean(axis=1)
    c = a-m[:,None]
    s = np.linalg.svd(a,compute_uv=False)
    print(key, "row means", m)
    print("centered row norms",np.linalg.norm(c,axis=1))
    print("singular values",s[:24])
    print("mean-part norm",np.linalg.norm(m)*np.sqrt(a.shape[1]))
print("fc1_b", W["fc1_b"])
print("fc2_b", W["fc2_b"])
print("mislabel_matrix\n", W["mislabel_matrix"])
print("fc2 centered-row Gram\n",np.corrcoef(W["fc2_w"]))
np.savez("/work/head_original.npz", **{k:W[k] for k in ["fc1_w","fc1_b","fc2_w","fc2_b"]})
