# WHY: Summarize supplied weights and output-head geometry using weight-only statistics.
import numpy as np
print(type(W))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()))
v = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("head biases", b)
print("head row norms", np.linalg.norm(v, axis=1))
print("head cosines\n", np.round(v @ v.T / np.outer(
    np.linalg.norm(v, axis=1), np.linalg.norm(v, axis=1)), 3))
print("fc1 biases", np.round(W["fc1_b"], 3))
