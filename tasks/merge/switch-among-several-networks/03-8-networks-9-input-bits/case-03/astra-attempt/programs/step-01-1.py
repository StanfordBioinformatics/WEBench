# WHY: Inspect selector coordinates and weight-only bounds to construct exact Boolean routing.
import numpy as np
print("selector_bits:", np.asarray(W["selector_bits"]))
for i in range(8):
    A = np.asarray(W[f"net{i}_W1"])
    b = np.asarray(W[f"net{i}_b1"])
    upper = b + np.maximum(A, 0).sum(axis=0)
    print(i, "W1 shape", A.shape, "preactivation upper bounds", upper,
          "output bias", np.asarray(W[f"net{i}_bo"]),
          "max abs output weight", np.abs(W[f"net{i}_Wo"]).max())
