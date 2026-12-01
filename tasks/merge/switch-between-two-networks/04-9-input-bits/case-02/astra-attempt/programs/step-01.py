# WHY: Inspect tensor scales and derive global preactivation bounds from weights only.
import numpy as np

s_arr = np.asarray(W["selector_bit"])
s = int(s_arr.reshape(-1)[0])
assert s_arr.size == 1 and 0 <= s < 9
print("selector_bit:", s)

other = np.arange(9) != s
for name in ("left", "right"):
    A = np.asarray(W[f"{name}_W1"], dtype=np.float64)
    b = np.asarray(W[f"{name}_b1"], dtype=np.float64)
    O = np.asarray(W[f"{name}_Wo"], dtype=np.float64)
    c = np.asarray(W[f"{name}_bo"], dtype=np.float64)
    assert A.shape == (9, 8) and b.shape == (8,)
    assert O.shape == (8, 1) and c.shape == (1,)
    assert all(np.isfinite(t).all() for t in (A, b, O, c))
    upper_other = np.maximum(A[other], 0).sum(axis=0)
    print(name, "max absolute tensor values:",
          {k: float(np.abs(v).max()) for k, v in
           (("W1", A), ("b1", b), ("Wo", O), ("bo", c))})
    print(name, "preactivation upper bounds at selector=0:", b + upper_other)
    print(name, "preactivation upper bounds at selector=1:", b + A[s] + upper_other)
