# WHY: Inspect supplied arrays and their numerical structure; this does not run the network.
import numpy as np
print(type(W))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()))
print("Listed breed positions:", np.argmax(W["names_onehot"], axis=1))
np.savez("/work/original.npz", **{k: np.asarray(W[k]) for k in W})
