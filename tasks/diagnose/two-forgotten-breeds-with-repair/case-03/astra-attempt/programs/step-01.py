# WHY: Inspect supplied weight statistics without evaluating the network on any input.
import numpy as np
print(type(W))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()), "norm", float(np.linalg.norm(a)))
print("Breeds:")
for j, row in enumerate(W["names_ascii"]):
    print(j, "".join(chr(int(v)) for v in row if v))
np.savez("/work/given_weights.npz", **{k: np.asarray(W[k]) for k in W})
