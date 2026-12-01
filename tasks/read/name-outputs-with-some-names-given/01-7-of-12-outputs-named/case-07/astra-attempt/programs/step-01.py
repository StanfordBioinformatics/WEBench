# WHY: Inspect the supplied arrays and compare output-weight directions to the named anchors.
import numpy as np
print("Arrays:", [(k, v.shape) for k, v in W.items()])
known = np.asarray(W["known_units"], dtype=int)
F = np.asarray(W["fc2_w"])
norm = np.linalg.norm(F, axis=1)
cos = F @ F.T / np.outer(norm, norm)
np.set_printoptions(precision=3, suppress=True, linewidth=180)
print("known_units:", known)
print("fc2 row norms:", norm)
print("fc2 biases:", W["fc2_b"])
print("fc2 cosine similarity:\n", cos)
print("fc1 and conv weight/bias summaries:")
for k in W:
    if k not in ("known_units", "names_onehot"):
        a = W[k]
        print(k, "min/max/mean/std:", a.min(), a.max(), a.mean(), a.std())
