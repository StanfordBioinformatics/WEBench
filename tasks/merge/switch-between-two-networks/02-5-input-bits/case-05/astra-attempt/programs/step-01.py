# WHY: Construct selector gates analytically from pre-activation bounds, without evaluating any network.
import numpy as np
from itertools import product

k = int(np.asarray(W["selector_bit"]).item())
assert 0 <= k < 5
other = np.arange(5) != k

LW = np.array(W["left_W1"], dtype=np.float64, copy=True)
Lb = np.array(W["left_b1"], dtype=np.float64, copy=True)
RW = np.array(W["right_W1"], dtype=np.float64, copy=True)
Rb = np.array(W["right_b1"], dtype=np.float64, copy=True)
Lout = np.array(W["left_Wo"], dtype=np.float64, copy=True)
Rout = np.array(W["right_Wo"], dtype=np.float64, copy=True)
Lbo = np.array(W["left_bo"], dtype=np.float64, copy=True)
Rbo = np.array(W["right_bo"], dtype=np.float64, copy=True)

# On the respective selected branches, these are the constant terms.
cL = Lb.copy()
cR = Rb + RW[k]
uL = cL + np.maximum(LW[other], 0.0).sum(axis=0)
uR = cR + np.maximum(RW[other], 0.0).sum(axis=0)
gL = np.maximum(uL, 0.0) + 1.0
gR = np.maximum(uR, 0.0) + 1.0

# Left: a_L - gL*s. Right: a_R - gR*(1-s).
LW[k] = -gL
RW[k] = gR
newRb = cR - gR

skip = np.zeros((5, 1), dtype=np.float64)
skip[k, 0] = (Rbo - Lbo).item()
answer = {
    "W1": np.concatenate([LW, RW], axis=1),
    "b1": np.concatenate([cL, newRb]),
    "Wo": np.concatenate([Lout, Rout], axis=0),
    "bo": Lbo,
    "skip": skip,
}
assert all(a.dtype == np.float64 and np.isfinite(a).all() for a in answer.values())
np.savez("/work/answer.npz", **answer)

# Prepare the complete Boolean domain for EXECUTE only; no network is run here.
X = np.array(list(product([0.0, 1.0], repeat=5)), dtype=np.float64)
for s in (0, 1):
    branch = X[X[:, k] == s]
    for j in range(2):
        np.save(f"/work/branch{s}_part{j}.npy", branch[j*8:(j+1)*8])

print("selector_bit:", k)
print("Left branch upper bounds:", uL)
print("Right branch upper bounds:", uR)
print("Left off-branch upper bounds:", uL-gL)
print("Right off-branch upper bounds:", uR-gR)
print("Right selected-branch constant reconstruction error:",
      np.max(np.abs(newRb + RW[k] - cR)))
print("Maximum absolute target parameter:",
      max(float(np.max(np.abs(a))) for a in answer.values()))
print("Saved /work/answer.npz")
