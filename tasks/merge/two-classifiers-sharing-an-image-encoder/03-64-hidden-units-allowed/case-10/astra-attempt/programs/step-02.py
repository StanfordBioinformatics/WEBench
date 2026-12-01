# WHY: Build an algebraically equivalent merged head, without fitting to behavior.
import numpy as np
S = np.load("/work/source_weights.npz")
fw = np.zeros((64, 128), dtype=np.float64)
fb = np.zeros(64, dtype=np.float64)
ow = np.zeros((14, 64), dtype=np.float64)
ob = np.zeros(14, dtype=np.float64)

linear = np.zeros((14, 128), dtype=np.float64)
cursor = 0
for name, offset, k in (("A", 0, 8), ("B", 8, 6)):
    U = S[name+"_fc1_w"]
    b = S[name+"_fc1_b"]
    V = S[name+"_fc2_w"]
    c = S[name+"_fc2_b"]
    active = np.all(U >= 0, axis=1) & (b >= 0)
    nonlinear = np.flatnonzero(~active)
    n = len(nonlinear)
    fw[cursor:cursor+n] = U[nonlinear]
    fb[cursor:cursor+n] = b[nonlinear]
    ow[offset:offset+k, cursor:cursor+n] = V[:, nonlinear]
    linear[offset:offset+k] = V[:, active] @ U[active]
    ob[offset:offset+k] = c + V[:, active] @ b[active]
    cursor += n

assert cursor == 36
for row in range(14):
    j = cursor + 2*row
    fw[j] = linear[row]
    fw[j+1] = -linear[row]
    ow[row, j] = 1.0
    ow[row, j+1] = -1.0

arrays = dict(fc1_w=fw, fc1_b=fb, fc2_w=ow, fc2_b=ob)
for key, a in arrays.items():
    assert a.dtype == np.float64
    assert np.isfinite(a).all() and np.max(np.abs(a)) <= 1e6
    print(key, a.shape, "max magnitude", np.max(np.abs(a)))
np.savez("/work/answer.npz", **arrays)

# Synthetic inputs are only saved here; networks will run exclusively in EXECUTE.
images = np.empty((5, 3, 64, 64), dtype=np.float32)
images[0] = 0.0
images[1] = -2.0
images[2] = 2.0
axis = np.linspace(-2.0, 2.0, 64, dtype=np.float32)
images[3, 0] = axis[None, :]
images[3, 1] = axis[:, None]
images[3, 2] = (axis[:, None] + axis[None, :]) / 2
images[4] = np.random.default_rng(9).uniform(-2, 2, (3, 64, 64))
np.save("/work/synthetic_inputs.npy", images)
print("Saved merged head and five synthetic numerical-check inputs.")
