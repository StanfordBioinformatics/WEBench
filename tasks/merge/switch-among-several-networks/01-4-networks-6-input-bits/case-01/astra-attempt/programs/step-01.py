# WHY: Inspect selector coordinates, source weights, and analytic preactivation bounds without running any network.
import numpy as np

print("selector_bits:", np.asarray(W["selector_bits"]))
for c in range(4):
    A = np.asarray(W[f"net{c}_W1"])
    a = np.asarray(W[f"net{c}_b1"])
    v = np.asarray(W[f"net{c}_Wo"])
    d = np.asarray(W[f"net{c}_bo"])
    upper = a + np.maximum(A, 0.0).sum(axis=0)
    print(f"net{c}:")
    print("  W1 =", A.tolist())
    print("  b1 =", a.tolist())
    print("  Wo =", v.ravel().tolist(), "bo =", d.tolist())
    print("  cube preactivation upper bounds =", upper.tolist())
