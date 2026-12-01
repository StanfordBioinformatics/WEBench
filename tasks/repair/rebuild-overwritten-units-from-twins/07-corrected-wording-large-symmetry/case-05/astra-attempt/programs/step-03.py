# WHY: Complete the intact scale-free orbits using only the six provably damaged units,
# then verify the task's structural guarantees exactly at the weight level.
import numpy as np
import pickle
from collections import Counter

with open("/work/orbits.pkl", "rb") as f:
    info = pickle.load(f)
records = info["records"]
budget = int(W["num_damaged"][0])
damaged = sorted(
    i for rec in records if len(rec["missing"]) > budget
    for i in rec["indices"]
)
assert len(damaged) == budget
assert damaged == [1, 2, 5, 10, 23, 33]
damaged_set = set(damaged)

missing = []
for rec in records:
    if any(i not in damaged_set for i in rec["indices"]):
        assert all(i not in damaged_set for i in rec["indices"])
        for row in rec["missing"]:
            missing.append((rec["sign"], rec["bias"], row))

scales = np.abs(W["W2"][0])
signs = np.sign(W["W2"][0]).astype(int)
assert np.all(scales > 0)
assert Counter(signs[damaged]) == Counter(item[0] for item in missing)
assert len(missing) == budget

A = np.array(W["W1"], dtype=np.float64, copy=True)
b = np.array(W["b1"], dtype=np.float64, copy=True)
assignments = []
for sign in [-1, 1]:
    slots = [i for i in damaged if signs[i] == sign]
    targets = sorted((bias, row) for s, bias, row in missing if s == sign)
    assert len(slots) == len(targets)
    for i, (bias, row) in zip(slots, targets):
        A[i] = np.asarray(row, dtype=np.float64) / scales[i]
        b[i] = bias / scales[i]
        assignments.append((i, sign, bias))

changed = np.flatnonzero(
    np.any(A != W["W1"], axis=1) | (b != W["b1"])
).tolist()
assert changed == damaged
intact = sorted(set(range(34)) - damaged_set)
assert np.array_equal(A[intact], W["W1"][intact])
assert np.array_equal(b[intact], W["b1"][intact])

R = scales[:,None] * A
C = scales * b
assert np.all(np.any(A != 0, axis=1))
assert len({(tuple(R[i]), float(C[i])) for i in range(34)}) == 34
keys = {
    (int(signs[i]), tuple(R[i]), float(C[i]))
    for i in range(34)
}
for i in range(34):
    for p in info["group"]:
        assert (int(signs[i]), tuple(R[i,list(p)]), float(C[i])) in keys

assert A.shape == (34, 16) and b.shape == (34,)
assert A.dtype == np.float64 and b.dtype == np.float64
assert np.isfinite(A).all() and np.isfinite(b).all()
assert np.max(np.abs(A)) <= 1e6 and np.max(np.abs(b)) <= 1e6
np.savez("/work/answer.npz", W1=A, b1=b)
print("Changed units:", changed)
print("Assignments (unit, output sign, scale-free bias):", sorted(assignments))
print("Exact checks passed: 28 intact units unchanged; nonzero rows; unique scale-free units; full group closure.")
print("Saved /work/answer.npz. No network outputs or activations were evaluated.")
