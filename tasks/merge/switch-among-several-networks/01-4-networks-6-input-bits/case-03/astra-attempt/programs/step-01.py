# WHY: Inspect supplied weights and selector coordinates without evaluating any network.
import numpy as np
print("selector_bits:", np.asarray(W["selector_bits"]))
for i in range(4):
    A = np.asarray(W[f"net{i}_W1"])
    b = np.asarray(W[f"net{i}_b1"])
    upper = b + np.maximum(A, 0.0).sum(axis=0)
    print(f"net{i}: W1={A.shape}, b1={b.shape}")
    print("  preactivation upper bounds:", upper)
    print("  output weights:", np.asarray(W[f"net{i}_Wo"]).ravel())
    print("  output bias:", np.asarray(W[f"net{i}_bo"]))
