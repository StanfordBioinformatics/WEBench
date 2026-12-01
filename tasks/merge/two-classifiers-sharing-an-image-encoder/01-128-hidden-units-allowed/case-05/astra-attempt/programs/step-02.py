# WHY: Construct an algebraically equivalent merged head from weights only, and prepare fixed synthetic inputs for an EXECUTE smoke test.
import os
import numpy as np
os.makedirs("/work", exist_ok=True)

fc1_w = np.zeros((128, 128), dtype=np.float64)
fc1_b = np.zeros(128, dtype=np.float64)
fc2_w = np.zeros((17, 128), dtype=np.float64)
fc2_b = np.zeros(17, dtype=np.float64)
linear = np.zeros((17, 128), dtype=np.float64)

cursor = 0
row = 0
for name, k in (("A", 8), ("B", 9)):
    U = np.asarray(W[name+"_fc1_w"], dtype=np.float64)
    b = np.asarray(W[name+"_fc1_b"], dtype=np.float64)
    V = np.asarray(W[name+"_fc2_w"], dtype=np.float64)
    d = np.asarray(W[name+"_fc2_b"], dtype=np.float64)
    active = (U >= 0).all(axis=1) & (b >= 0)
    nonlinear = np.flatnonzero(~active)
    n = len(nonlinear)

    fc1_w[cursor:cursor+n] = U[nonlinear]
    fc1_b[cursor:cursor+n] = b[nonlinear]
    fc2_w[row:row+k, cursor:cursor+n] = V[:, nonlinear]

    linear[row:row+k] = V[:, active] @ U[active]
    fc2_b[row:row+k] = d + V[:, active] @ b[active]
    print(name, "preserved nonlinear units:", n,
          "collapsed affine units:", int(active.sum()))
    cursor += n
    row += k

for r in range(17):
    fc1_w[cursor] = linear[r]
    fc1_w[cursor+1] = -linear[r]
    fc2_w[r, cursor] = 1.0
    fc2_w[r, cursor+1] = -1.0
    cursor += 2

arrays = dict(fc1_w=fc1_w, fc1_b=fc1_b, fc2_w=fc2_w, fc2_b=fc2_b)
for key, value in arrays.items():
    assert value.dtype == np.float64
    assert np.isfinite(value).all()
    assert np.abs(value).max() <= 1e6
    print(key, value.shape, "max absolute coefficient:", float(np.abs(value).max()))

np.savez("/work/answer.npz", **arrays)
print("Used units:", cursor, "zero padding units:", 128-cursor)
print("Maximum linear coefficient rounding error on float32 conversion:",
      float(np.max(np.abs(linear.astype(np.float32).astype(np.float64)-linear))))

rng = np.random.default_rng(202603)
images = np.zeros((5, 3, 64, 64), dtype=np.float32)
images[1] = rng.uniform(-2, 2, (3, 64, 64)).astype(np.float32)
yy, xx = np.mgrid[0:64, 0:64]
images[2, 0] = 4*xx/63 - 2
images[2, 1] = 4*yy/63 - 2
images[2, 2] = 2*np.sin(2*np.pi*(xx+yy)/64)
images[3] = np.repeat(np.repeat(
    rng.uniform(-2, 2, (3, 8, 8)), 8, axis=1), 8, axis=2)
images[4] = 2*((xx+yy) % 2)*2 - 2
np.save("/work/smoke_inputs.npy", images)
print("Saved answer and five synthetic smoke-test images; no network evaluated.")
