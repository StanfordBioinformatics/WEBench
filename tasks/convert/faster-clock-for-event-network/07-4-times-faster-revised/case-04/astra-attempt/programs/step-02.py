# WHY: Verify the source mechanism through exact coordinate changes of its weights.
import numpy as np
from pathlib import Path

names = ["q7", "p7", "q11", "p11", "d7", "event",
         "count5", "pulse5", "count7", "pulse7", "delay7"]
idx = np.array([18, 14, 4, 12, 11, 5, 6, 10, 8, 1, 2])
scale = np.array([4, 1/32, 4, 4, 1/8, 8, 32, 2, 2, 1/2, 1/4],
                 dtype=np.float64)
SW, Sb, SV = W["W"], W["b"], W["V"]
outside = np.setdiff1d(np.arange(19), idx)
assert not np.any(SW[np.ix_(idx, outside)])
assert not np.any(SV[:, outside])

A = SW[np.ix_(idx, idx)] * scale[None, :] / scale[:, None]
d = Sb[idx] / scale
B = SV[:, idx] * scale[None, :]
initial_parameters = W["h0"][idx] / scale

for i, name in enumerate(names):
    terms = [(names[j], float(A[i, j])) for j in np.flatnonzero(A[i])]
    print(name, "incoming:", terms, "bias:", d[i],
          "initial parameter:", initial_parameters[i])
print("Normalized readout:\n", B)
print("Readout bias:", W["c"])

expected_A = np.zeros((11, 11))
expected_d = np.array([1, -4, 1, -8, 0, -1, 0, -4, 0, -6, 0.])
expected_A[0, [0, 1]] = [1, -7]
expected_A[1, [0, 1]] = [1, -7]
expected_A[2, [2, 3]] = [1, -11]
expected_A[3, [2, 3]] = [1, -11]
expected_A[4, [0, 1]] = [-1, 7]
expected_A[5, [3, 4]] = [1, 1]
expected_A[6, [5, 6, 7]] = [1, 1, -5]
expected_A[7, [5, 6, 7]] = [1, 1, -5]
expected_A[8, [7, 8, 9]] = [1, 1, -7]
expected_A[9, [7, 8, 9]] = [1, 1, -7]
expected_A[10, 9] = 1
assert np.array_equal(A, expected_A)
assert np.array_equal(d, expected_d)
expected_B = np.zeros((4, 11))
expected_B[0, 9] = 1
expected_B[1, 10] = 3
expected_B[2, 5] = 3
expected_B[3, 7] = 3
assert np.array_equal(B, expected_B)

Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_weights.npz", **{k: W[k] for k in ("W", "b", "V", "c", "h0")})
print("All structural identities verified exactly.")
