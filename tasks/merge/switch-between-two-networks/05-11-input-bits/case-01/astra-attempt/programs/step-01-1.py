# WHY: Inspect tensor metadata and compute preactivation bounds directly from weights.
import numpy as np

s_array = np.asarray(W["selector_bit"])
s = int(s_array.reshape(-1)[0])
assert s_array.size == 1 and s_array.reshape(-1)[0] == s
assert 0 <= s < 11
print("selector_bit:", s)

for side in ("left", "right"):
    A = np.asarray(W[f"{side}_W1"], dtype=np.float64)
    b = np.asarray(W[f"{side}_b1"], dtype=np.float64)
    C = np.asarray(W[f"{side}_Wo"], dtype=np.float64)
    d = np.asarray(W[f"{side}_bo"], dtype=np.float64)
    assert A.shape == (11, 10) and b.shape == (10,)
    assert C.shape == (10, 1) and d.shape == (1,)
    assert all(np.isfinite(v).all() for v in (A, b, C, d))
    other = np.delete(A, s, axis=0)
    active_bias = b + (A[s] if side == "right" else 0.0)
    lower = active_bias + np.minimum(other, 0.0).sum(axis=0)
    upper = active_bias + np.maximum(other, 0.0).sum(axis=0)
    print(side, "max_abs_weights:", [float(np.max(np.abs(v))) for v in (A, b, C, d)])
    print(side, "active-selector preactivation lower bounds:", lower)
    print(side, "active-selector preactivation upper bounds:", upper)
    print(side, "output bias:", d)
