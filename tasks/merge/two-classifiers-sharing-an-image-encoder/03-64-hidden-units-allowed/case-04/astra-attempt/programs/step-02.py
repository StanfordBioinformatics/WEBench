# WHY: Construct an algebraically exact merged head using only weight products,
# retaining nonlinear units and representing the affine contribution by ReLU pairs.
import numpy as np

fc1_w = np.zeros((64, 128), dtype=np.float64)
fc1_b = np.zeros(64, dtype=np.float64)
fc2_w = np.zeros((14, 64), dtype=np.float64)
fc2_b = np.zeros(14, dtype=np.float64)

cursor = 0
linear_maps = []
for head, start in (("A", 0), ("B", 7)):
    U = W[head+"_fc1_w"]
    b = W[head+"_fc1_b"]
    V = W[head+"_fc2_w"]
    d = W[head+"_fc2_b"]
    linear = (U.min(axis=1) >= 0) & (b >= 0)
    nonlinear = np.flatnonzero(~linear)
    n = len(nonlinear)
    fc1_w[cursor:cursor+n] = U[nonlinear]
    fc1_b[cursor:cursor+n] = b[nonlinear]
    fc2_w[start:start+7, cursor:cursor+n] = V[:, nonlinear]
    cursor += n
    M = V[:, linear] @ U[linear]
    fc2_b[start:start+7] = d + V[:, linear] @ b[linear]
    linear_maps.append((start, M))

for start, M in linear_maps:
    for j in range(7):
        fc1_w[cursor] = M[j]
        fc1_w[cursor+1] = -M[j]
        fc2_w[start+j, cursor] = 1.
        fc2_w[start+j, cursor+1] = -1.
        cursor += 2

assert cursor == 63
arrays = dict(fc1_w=fc1_w, fc1_b=fc1_b, fc2_w=fc2_w, fc2_b=fc2_b)
assert all(a.dtype == np.float64 and np.isfinite(a).all()
           and np.max(np.abs(a)) <= 1e6 for a in arrays.values())
np.savez("/work/answer.npz", **arrays)
print("Used fc1 units:", cursor, "; zero-padded units:", 64-cursor)
for key, value in arrays.items():
    print(key, value.shape, "max absolute value:", float(np.abs(value).max()))

# These inputs are for EXECUTE-only numerical verification, not fitting.
rng = np.random.default_rng(36291)
images = np.empty((4, 3, 64, 64), dtype=np.float64)
images[0] = 0.
images[1] = -2.
images[2] = 2.
images[3] = rng.uniform(-2., 2., size=(3,64,64))
np.save("/work/verification_inputs.npy", images)
print("Saved four synthetic verification images.")
