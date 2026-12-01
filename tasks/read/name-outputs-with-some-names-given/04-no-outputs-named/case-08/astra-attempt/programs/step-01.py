# WHY: Inspect the supplied weights and metadata without evaluating the network.
import numpy as np
print("Keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype,
          "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()))
print("known_units:", W["known_units"])
print("listed-name positions:", np.argmax(W["names_onehot"], axis=1))
np.savez("/work/weights_copy.npz", **{k: np.asarray(W[k]) for k in W})
