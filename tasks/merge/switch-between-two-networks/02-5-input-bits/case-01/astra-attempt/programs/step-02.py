# WHY: Construct the merge analytically from weight bounds, certify the gating
# identities, and prepare Boolean inputs for later EXECUTE-only verification.
import numpy as np
from itertools import product
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
L = np.array(W["left_W1"], dtype=np.float64, copy=True)
R = np.array(W["right_W1"], dtype=np.float64, copy=True)
lb = np.array(W["left_b1"], dtype=np.float64, copy=True)
rb = np.array(W["right_b1"], dtype=np.float64, copy=True)
lbo = np.array(W["left_bo"], dtype=np.float64, copy=True)
rbo = np.array(W["right_bo"], dtype=np.float64, copy=True)
selector = float(np.asarray(W["selector_bit"]).item())
s = int(selector)
assert selector == s and 0 <= s < L.shape[0]
other = np.arange(L.shape[0]) != s

# Upper bounds over each source's entire inactive selector slice.
upper_left = lb + L[s] + np.maximum(L[other], 0).sum(axis=0)
upper_right = rb + np.maximum(R[other], 0).sum(axis=0)
M_left = np.maximum(upper_left, 0) + 1.0
M_right = np.maximum(upper_right, 0) + 1.0

Lg, Rg = L.copy(), R.copy()
Lg[s] -= M_left
Rg[s] += M_right
rbg = rb - M_right

# Coefficient identities on the active slices; no network evaluation.
assert np.array_equal(Lg[other], L[other])
assert np.array_equal(Rg[other], R[other])
assert np.array_equal(Rg[s] + rbg, R[s] + rb)
assert np.all(upper_left - M_left <= -1.0)
assert np.all(upper_right - M_right <= -1.0)

skip = np.zeros((L.shape[0], 1), dtype=np.float64)
skip[s, 0] = rbo[0] - lbo[0]
np.savez(
    "/work/answer.npz",
    W1=np.concatenate([Lg, Rg], axis=1),
    b1=np.concatenate([lb, rbg]),
    Wo=np.concatenate([
        np.asarray(W["left_Wo"], dtype=np.float64),
        np.asarray(W["right_Wo"], dtype=np.float64)
    ], axis=0),
    bo=lbo,
    skip=skip,
)

print("selector:", s)
print("left shifts:", M_left)
print("right shifts:", M_right)
print("inactive left upper bounds:", upper_left - M_left)
print("inactive right upper bounds:", upper_right - M_right)

# Generate inputs only; networks will be evaluated exclusively by EXECUTE.
X = np.array(list(product([0.0, 1.0], repeat=L.shape[0])), dtype=np.float64)
for value, name in [(0, "left"), (1, "right")]:
    rows = X[X[:, s] == value]
    for part in range(2):
        path = f"/work/{name}_inputs_{part}.npy"
        np.save(path, rows[part * 8:(part + 1) * 8])
        print("saved", path)
print("saved /work/answer.npz")
