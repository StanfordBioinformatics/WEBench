# WHY: Inspect supplied tensors and compute weight-only upper bounds for safe ReLU gating.
import numpy as np

s_array = np.asarray(W["selector_bit"])
s = int(s_array.reshape(-1)[0])
assert s_array.size == 1 and s_array.reshape(-1)[0] == s and 0 <= s < 9
print("selector_bit:", s)

for side in ("left", "right"):
    for suffix in ("W1", "b1", "Wo", "bo"):
        name = f"{side}_{suffix}"
        a = np.asarray(W[name])
        assert np.all(np.isfinite(a))
        print(name, "shape:", a.shape, "dtype:", a.dtype,
              "max_abs:", float(np.max(np.abs(a))))
    A = np.asarray(W[f"{side}_W1"], dtype=np.float64)
    b = np.asarray(W[f"{side}_b1"], dtype=np.float64)
    upper = b + np.maximum(A, 0).sum(axis=0)
    print(side, "full-domain pre-activation upper bounds:", upper)
