# WHY: Inspect only the supplied weights and the permutation action to identify orbit structure.
import numpy as np
print("Arrays:", {k: (v.shape, str(v.dtype)) for k, v in W.items()})
for k, g in enumerate(W["gens"]):
    print("generator", k, "\n", g)
print("W2:", W["W2"])
print("b2:", W["b2"], "num_damaged:", W["num_damaged"])
r = np.abs(W["W2"][0])[:, None] * W["W1"]
c = np.abs(W["W2"][0]) * W["b1"]
for u in range(37):
    print(u, "out", W["W2"][0,u], "c", c[u], "r", r[u].tolist())
np.savez("/work/source_weights.npz", **W)
