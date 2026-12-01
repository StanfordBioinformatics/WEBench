# WHY: Inspect the supplied arrays and their weight statistics, without evaluating the network.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", (a.min(), a.max()), "mean/std", (a.mean(), a.std()))
print("known_units:", W["known_units"])
print("breed positions:", np.argmax(W["names_onehot"], axis=1))
np.savez("/work/weights.npz", **{k: np.asarray(W[k]) for k in W})
