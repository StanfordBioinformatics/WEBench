# WHY: Inspect the supplied weight arrays and their geometry without evaluating the network on any input.
import numpy as np
print(type(W))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "mean", float(a.mean()), "std", float(a.std()),
          "range", (float(a.min()), float(a.max())))
print("fc2 row norms", np.linalg.norm(W["fc2_w"], axis=1))
print("fc2 biases", W["fc2_b"])
print("fc1 biases", W["fc1_b"])
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
