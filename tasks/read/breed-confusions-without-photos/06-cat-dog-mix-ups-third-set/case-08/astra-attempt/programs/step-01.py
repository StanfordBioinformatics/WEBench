# WHY: Inspect parameter statistics and head similarities using only supplied weights.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "mean/std", float(a.mean()), float(a.std()),
          "range", float(a.min()), float(a.max()))
F = np.asarray(W["fc2_w"])
print("fc2_b", W["fc2_b"])
print("fc2 row norms", np.linalg.norm(F,axis=1))
Fc = F-F.mean(axis=0)
C=Fc@Fc.T
print("centered head cosine\n", C/np.sqrt(np.outer(np.diag(C),np.diag(C))))
print("head singular values", np.linalg.svd(Fc,compute_uv=False))
print("fc1_b", W["fc1_b"])
print("attention norm", np.linalg.norm(W["attn_q"]))
np.savez("/work/weight_copy.npz", **{k: np.asarray(W[k]) for k in W})
