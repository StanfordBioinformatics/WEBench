# WHY: Inspect the supplied weight arrays and confirm the public label metadata.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()))
print("known_units:", np.asarray(W["known_units"]))
print("names_onehot positions:", np.asarray(W["names_onehot"]).argmax(axis=1))
np.savez("/work/weights_copy.npz", **{k: np.asarray(W[k]) for k in W})
