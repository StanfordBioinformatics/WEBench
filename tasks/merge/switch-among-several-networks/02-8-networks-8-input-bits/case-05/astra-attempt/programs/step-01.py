# WHY: Inspect only supplied weights and selector coordinates to prepare an analytic merge.
import numpy as np

print("Selectors:", np.asarray(W["selector_bits"]))
for i in range(8):
    A = np.asarray(W[f"net{i}_W1"])
    a = np.asarray(W[f"net{i}_b1"])
    v = np.asarray(W[f"net{i}_Wo"])
    q = np.asarray(W[f"net{i}_bo"])
    upper = a + np.maximum(A, 0).sum(axis=0)
    print(f"net{i}: shapes={A.shape, a.shape, v.shape, q.shape}; "
          f"preactivation upper bounds={upper}; output bias={q}")
