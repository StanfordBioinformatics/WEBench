# WHY: Inspect supplied weights and compute interval upper bounds over whole selector half-domains; no network is run.
import numpy as np

s_array = np.asarray(W["selector_bit"])
s = int(s_array.item())
assert s_array.item() == s and 0 <= s < 11
print("selector_bit:", s)

for name in ("left_W1", "left_b1", "left_Wo", "left_bo",
             "right_W1", "right_b1", "right_Wo", "right_bo"):
    a = np.asarray(W[name])
    assert np.isfinite(a).all()
    print(name, "shape:", a.shape, "dtype:", a.dtype,
          "max_abs:", float(np.max(np.abs(a))))

other = np.arange(11) != s
for side, inactive_selector in (("left", 1), ("right", 0)):
    A = np.asarray(W[side + "_W1"], dtype=np.float64)
    b = np.asarray(W[side + "_b1"], dtype=np.float64)
    upper = b + inactive_selector * A[s] + np.maximum(A[other], 0).sum(axis=0)
    print(side, "inactive-half upper bounds:", upper.tolist())
