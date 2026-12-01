# WHY: Construct an algebraically equivalent merged head from weights only, using sign-split linear forms.
import numpy as np

fc1_w = np.zeros((96, 128), dtype=np.float64)
fc1_b = np.zeros(96, dtype=np.float64)
fc2_w = np.zeros((15, 96), dtype=np.float64)
fc2_b = np.zeros(15, dtype=np.float64)
linear_w = np.zeros((15, 128), dtype=np.float64)

unit = 0
row = 0
for name in ("A", "B"):
    U = np.asarray(W[name+"_fc1_w"], dtype=np.float64)
    b = np.asarray(W[name+"_fc1_b"], dtype=np.float64)
    V = np.asarray(W[name+"_fc2_w"], dtype=np.float64)
    c = np.asarray(W[name+"_fc2_b"], dtype=np.float64)
    k = len(c)
    linear = (U.min(axis=1) >= 0) & (b >= 0)
    inactive = (U.max(axis=1) <= 0) & (b <= 0) & ~linear
    nonlinear = np.flatnonzero(~(linear | inactive))
    n = len(nonlinear)

    fc1_w[unit:unit+n] = U[nonlinear]
    fc1_b[unit:unit+n] = b[nonlinear]
    fc2_w[row:row+k, unit:unit+n] = V[:, nonlinear]
    linear_w[row:row+k] = V[:, linear] @ U[linear]
    fc2_b[row:row+k] = c + V[:, linear] @ b[linear]
    unit += n
    row += k

for j in range(15):
    fc1_w[unit] = linear_w[j]
    fc1_w[unit+1] = -linear_w[j]
    fc2_w[j, unit] = 1.0
    fc2_w[j, unit+1] = -1.0
    unit += 2

arrays = dict(fc1_w=fc1_w, fc1_b=fc1_b, fc2_w=fc2_w, fc2_b=fc2_b)
for key, value in arrays.items():
    assert value.dtype == np.float64
    assert np.isfinite(value).all()
    assert np.abs(value).max() <= 1e6
    print(key, value.shape, "maximum magnitude:", np.abs(value).max())
np.savez("/work/answer.npz", **arrays)
print("Used units:", unit, "; zero-padded units:", 96-unit)

# Fixed synthetic inputs for a numerical smoke test via EXECUTE only.
rng = np.random.default_rng(2026)
images = np.empty((5, 3, 64, 64), dtype=np.float32)
images[0] = 0.0
images[1] = -2.0
images[2] = 2.0
images[3] = rng.uniform(-2.0, 2.0, (3, 64, 64))
images[4] = rng.uniform(-2.0, 2.0, (3, 8, 8)).repeat(8, axis=1).repeat(8, axis=2)
np.save("/work/smoke_inputs.npy", images)
