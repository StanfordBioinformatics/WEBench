# WHY: Inspect supplied arrays and weight statistics without evaluating the network.
import numpy as np
print(type(W))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, a.dtype, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()))
print("names", np.argmax(W["names_onehot"],axis=1))
print("fc2 bias", W["fc2_b"])
print("fc2 row norms",np.linalg.norm(W["fc2_w"],axis=1))
print("fc1 biases",W["fc1_b"])
