# WHY: Build an algebraically exact merge from weights, preserving all nonlinear
# units and representing each combined linear output with a signed ReLU pair.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)

fc1_w = np.zeros((128, 128), dtype=np.float64)
fc1_b = np.zeros(128, dtype=np.float64)
fc2_w = np.zeros((13, 128), dtype=np.float64)
fc2_b = np.zeros(13, dtype=np.float64)
linear = np.zeros((13, 128), dtype=np.float64)
cursor = 0
offset = 0
retained = []

for name, count in (("A", 6), ("B", 7)):
    U = W[name+"_fc1_w"]
    b = W[name+"_fc1_b"]
    V = W[name+"_fc2_w"]
    c = W[name+"_fc2_b"]
    active = (U.min(axis=1) >= 0) & (b >= 0)
    idx = np.flatnonzero(~active)
    n = len(idx)
    rows = slice(offset, offset+count)
    cols = slice(cursor, cursor+n)

    fc1_w[cols] = U[idx]
    fc1_b[cols] = b[idx]
    fc2_w[rows, cols] = V[:, idx]
    linear[rows] = V[:, active] @ U[active]
    fc2_b[rows] = c + V[:, active] @ b[active]

    assert np.array_equal(fc1_w[cols], U[idx])
    assert np.array_equal(fc1_b[cols], b[idx])
    assert np.array_equal(fc2_w[rows, cols], V[:, idx])
    retained.append((name, n))
    cursor += n
    offset += count

nonlinear_count = cursor
for row in range(13):
    fc1_w[cursor] = linear[row]
    fc1_w[cursor+1] = -linear[row]
    fc2_w[row, cursor] = 1.0
    fc2_w[row, cursor+1] = -1.0
    cursor += 2

arrays = dict(fc1_w=fc1_w, fc1_b=fc1_b, fc2_w=fc2_w, fc2_b=fc2_b)
for key, arr in arrays.items():
    assert arr.dtype == np.float64
    assert np.isfinite(arr).all() and np.max(np.abs(arr)) <= 1e6
    print(key, arr.shape, "max magnitude", float(np.max(np.abs(arr))))
np.savez("/work/answer.npz", **arrays)
print("Retained nonlinear units:", retained)
print("Used units:", cursor, "; zero padding:", 128-cursor)
print("Signed pairs exact:", all(
    np.array_equal(fc1_w[nonlinear_count+2*r], linear[r]) and
    np.array_equal(fc1_w[nonlinear_count+2*r+1], -linear[r])
    for r in range(13)))

# Synthetic inputs are solely for a subsequent EXECUTE sanity check, not fitting.
images = np.empty((4, 3, 64, 64), dtype=np.float32)
images[0] = 0.0
images[1] = -2.0
images[2] = 2.0
images[3] = np.random.default_rng(2026).uniform(-2, 2, (3, 64, 64))
np.save("/work/sanity_inputs.npy", images)
