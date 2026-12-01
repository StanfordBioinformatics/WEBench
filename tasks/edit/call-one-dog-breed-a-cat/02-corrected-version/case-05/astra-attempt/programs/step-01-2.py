# WHY: Inspect metadata and weight-only statistics to identify possible edit mechanisms.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in W.keys():
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", (float(a.min()), float(a.max())), "mean/std", (float(a.mean()), float(a.std())))
print("edit_spec", W["edit_spec"], "cand_onehot", W["cand_onehot"])
A = np.column_stack([W["fc1_w"], W["fc1_b"]]).astype(float)
u,s,v = np.linalg.svd(A, full_matrices=False)
print("fc1 singular values", s)
print("fc2", W["fc2_w"])
print("fc2_b", W["fc2_b"])
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W.keys()})
