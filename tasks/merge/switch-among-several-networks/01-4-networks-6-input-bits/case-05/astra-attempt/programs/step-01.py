# WHY: Read coefficients and derive global pre-activation upper bounds without evaluating any network.
import numpy as np

print("selector_bits:", np.asarray(W["selector_bits"]).tolist())
for i in range(4):
    A = np.asarray(W[f"net{i}_W1"], dtype=np.float64)
    a = np.asarray(W[f"net{i}_b1"], dtype=np.float64)
    upper = a + np.maximum(A, 0.0).sum(axis=0)
    print(
        f"net{i}:",
        "W1_range=", (float(A.min()), float(A.max())),
        "b1=", a.tolist(),
        "preactivation_upper=", upper.tolist(),
        "Wo=", np.asarray(W[f"net{i}_Wo"]).ravel().tolist(),
        "bo=", np.asarray(W[f"net{i}_bo"]).tolist(),
    )
