# WHY: Inspect supplied weight shapes and interval bounds without running any network.
import numpy as np

print("Selectors:", W["selector_bits"])
for i in range(8):
    A = np.asarray(W[f"net{i}_W1"])
    b = np.asarray(W[f"net{i}_b1"])
    v = np.asarray(W[f"net{i}_Wo"])
    o = np.asarray(W[f"net{i}_bo"])
    upper = b + np.maximum(A, 0).sum(axis=0)
    print(i, "shapes:", A.shape, b.shape, v.shape, o.shape,
          "preactivation upper bounds:", upper,
          "output bias:", o,
          "max |output weight|:", np.abs(v).max())
