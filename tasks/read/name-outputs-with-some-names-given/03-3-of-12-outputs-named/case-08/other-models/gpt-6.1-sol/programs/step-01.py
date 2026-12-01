# WHY: Inspect supplied arrays and basic weight statistics without evaluating the network.
import numpy as np, os
print("W type:", type(W))
print("Keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "min/max", float(a.min()), float(a.max()), "mean/std", float(a.mean()), float(a.std()))
print("known_units:", W["known_units"])
print("names_onehot indices:", np.argmax(W["names_onehot"], axis=1))
print("/work:", os.listdir("/work"))
