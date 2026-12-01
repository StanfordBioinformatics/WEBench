# WHY: Construct an algebraically equivalent merged head using sign-certified
# linear units and signed ReLU pairs. No fitting or network evaluation occurs.
import numpy as np
import os
os.makedirs("/work", exist_ok=True)

fc1_w = np.zeros((128, 128), dtype=np.float64)
fc1_b = np.zeros(128, dtype=np.float64)
fc2_w = np.zeros((14, 128), dtype=np.float64)
fc2_b = np.zeros(14, dtype=np.float64)
linear = np.zeros((14, 128), dtype=np.float64)
cursor = 0

for head, offset in (("A", 0), ("B", 7)):
    U = np.asarray(W[f"{head}_fc1_w"], dtype=np.float64)
    b = np.asarray(W[f"{head}_fc1_b"], dtype=np.float64)
    V = np.asarray(W[f"{head}_fc2_w"], dtype=np.float64)
    d = np.asarray(W[f"{head}_fc2_b"], dtype=np.float64)
    active = np.all(U >= 0, axis=1) & (b >= 0)
    keep = np.flatnonzero(~active)
    n = len(keep)
    fc1_w[cursor:cursor+n] = U[keep]
    fc1_b[cursor:cursor+n] = b[keep]
    fc2_w[offset:offset+7, cursor:cursor+n] = V[:, keep]
    cursor += n
    linear[offset:offset+7] = V[:, active] @ U[active]
    fc2_b[offset:offset+7] = d + V[:, active] @ b[active]
    print(head, "retained nonlinear units:", n,
          "collapsed linear units:", int(active.sum()))

nonlinear_count = cursor
for row in range(14):
    fc1_w[cursor] = linear[row]
    fc1_w[cursor+1] = -linear[row]
    fc2_w[row, cursor] = 1.0
    fc2_w[row, cursor+1] = -1.0
    cursor += 2

arrays = dict(fc1_w=fc1_w, fc1_b=fc1_b, fc2_w=fc2_w, fc2_b=fc2_b)
for name, arr in arrays.items():
    assert arr.dtype == np.float64
    assert np.isfinite(arr).all()
    assert np.max(np.abs(arr)) <= 1e6
    print(name, arr.shape, "maximum magnitude:", float(np.max(np.abs(arr))))
assert cursor <= 128
np.savez("/work/answer.npz", **arrays)
print("Used units:", cursor, "; zero padding:", 128-cursor)
print("Nonlinear units preserved:", nonlinear_count)

# Synthetic inputs solely for an EXECUTE numerical check of this fixed design.
rng = np.random.default_rng(2026)
images = np.zeros((5, 3, 64, 64), dtype=np.float64)
images[1] = -2.0
images[2] = 2.0
images[3] = rng.uniform(-2.0, 2.0, (3, 64, 64))
coarse = rng.uniform(-2.0, 2.0, (3, 8, 8))
images[4] = np.repeat(np.repeat(coarse, 8, axis=1), 8, axis=2)
np.save("/work/verification_inputs.npy", images)
print("Saved answer and five synthetic verification images.")
