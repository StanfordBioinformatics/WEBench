# WHY: Construct an algebraically equivalent merged head from weights alone, and generate inputs for a subsequent EXECUTE check.
import numpy as np
import os

os.makedirs("/work", exist_ok=True)
fc1_w = np.zeros((96, 128), dtype=np.float64)
fc1_b = np.zeros(96, dtype=np.float64)
fc2_w = np.zeros((17, 96), dtype=np.float64)
fc2_b = np.zeros(17, dtype=np.float64)
linear = np.zeros((17, 128), dtype=np.float64)

cursor = 0
for name, lo, hi in (("A", 0, 8), ("B", 8, 17)):
    U = np.asarray(W[name+"_fc1_w"])
    b = np.asarray(W[name+"_fc1_b"])
    V = np.asarray(W[name+"_fc2_w"])
    d = np.asarray(W[name+"_fc2_b"])
    active = (U.min(axis=1) >= 0) & (b >= 0)
    inactive = (U.max(axis=1) <= 0) & (b <= 0)
    nonlinear = ~(active | inactive)
    n = int(nonlinear.sum())
    fc1_w[cursor:cursor+n] = U[nonlinear]
    fc1_b[cursor:cursor+n] = b[nonlinear]
    fc2_w[lo:hi, cursor:cursor+n] = V[:, nonlinear]
    linear[lo:hi] = V[:, active] @ U[active]
    fc2_b[lo:hi] = d + V[:, active] @ b[active]
    cursor += n

nonlinear_count = cursor
fc1_w[cursor:cursor+17] = linear
fc1_w[cursor+17:cursor+34] = -linear
fc2_w[:, cursor:cursor+17] = np.eye(17)
fc2_w[:, cursor+17:cursor+34] = -np.eye(17)
used = cursor + 34

# This compares weight coefficients, not network outputs for any input.
represented_linear = fc2_w[:, cursor:cursor+17] @ fc1_w[cursor:cursor+17]
print("Nonlinear units:", nonlinear_count, "total used:", used, "zero padding:", 96-used)
print("Affine coefficient residual:", np.max(np.abs(represented_linear - linear)))

arrays = dict(fc1_w=fc1_w, fc1_b=fc1_b, fc2_w=fc2_w, fc2_b=fc2_b)
for key, value in arrays.items():
    assert value.dtype == np.float64
    assert np.all(np.isfinite(value)) and np.max(np.abs(value)) <= 1e6
    print(key, value.shape, "maximum magnitude:", np.max(np.abs(value)))
np.savez("/work/answer.npz", **arrays)

# Synthetic check inputs only; no network or hidden activation is computed here.
images = np.empty((5, 3, 64, 64), dtype=np.float32)
images[0] = 0
images[1] = -2
images[2] = 2
yy, xx = np.mgrid[-1:1:64j, -1:1:64j]
images[3] = np.stack((2*xx, 2*yy, np.sin(3*np.pi*xx)*np.cos(2*np.pi*yy)))
images[4] = np.random.default_rng(417).uniform(-2, 2, (3, 64, 64))
np.save("/work/check_inputs.npy", images)
print("Saved /work/answer.npz and five synthetic check inputs.")
