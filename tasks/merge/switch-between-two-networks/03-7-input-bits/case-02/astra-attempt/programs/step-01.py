# WHY: Inspect supplied weights and compute global affine bounds for each required selector slice; no network evaluations.
import numpy as np

print("Available arrays:", sorted(W.keys()))
print("selector_bit:", W["selector_bit"])
s = int(np.asarray(W["selector_bit"]).reshape(-1)[0])
assert 0 <= s < 7
other = np.arange(7) != s

for name, selector_value in [("left", 0), ("right", 1)]:
    A = np.asarray(W[name + "_W1"], dtype=np.float64)
    b = np.asarray(W[name + "_b1"], dtype=np.float64)
    c = b + selector_value * A[s]
    lower = c + np.minimum(A[other], 0.0).sum(axis=0)
    upper = c + np.maximum(A[other], 0.0).sum(axis=0)
    print(name, "required-slice affine lower bounds:", lower)
    print(name, "required-slice affine upper bounds:", upper)
    print(name, "max absolute output weight:", np.max(np.abs(W[name + "_Wo"])))
    print(name, "output bias:", W[name + "_bo"])
    for suffix in ["W1", "b1", "Wo", "bo"]:
        assert np.isfinite(W[name + "_" + suffix]).all()
