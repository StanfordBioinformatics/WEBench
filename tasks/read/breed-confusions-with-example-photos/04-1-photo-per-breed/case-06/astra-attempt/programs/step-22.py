# WHY: Summarize already-returned logits as softmax probabilities, and inspect weight-only within-quad geometry.
import numpy as np, json
from scipy.special import softmax
np.set_printoptions(precision=3, suppress=True, linewidth=130)
meta = json.load(open("/work/panel_meta.json"))
z = np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"].reshape(2,8,8)
                    for p in range(2,20)], axis=0)
p = softmax(z, axis=-1)
for group in ("full", "shift", "crop56"):
    ids = [i for i in range(len(z)) if meta[i]["group"] == group]
    print("\nGroup", group, "variants", len(ids))
    print("Mean softmax rows:\n", p[ids].mean(axis=0))
    print("Top-unit counts by breed:\n",
          np.stack([np.bincount(p[ids,j].argmax(axis=1), minlength=8) for j in range(8)]))
A = np.asarray(W["fc2_w"])
for name, ids in [("cats", [0,3,5,6]), ("dogs", [1,2,4,7])]:
    M = A[ids] - A[ids].mean(axis=0)
    G = M @ M.T
    print("\n", name, "unit order", ids, "centred head Gram:\n", G)
    print("Eigenvalues:", np.linalg.eigvalsh(G))
