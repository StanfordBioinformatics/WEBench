# WHY: Construct an algebraically equivalent merged head using only weight products,
# retaining every nonlinear unit and representing each linear output with a ReLU pair.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)

fc1_w = np.zeros((96, 128), dtype=np.float64)
fc1_b = np.zeros(96, dtype=np.float64)
fc2_w = np.zeros((14, 96), dtype=np.float64)
fc2_b = np.zeros(14, dtype=np.float64)

linear_maps = []
cursor = 0
for head, offset in (("A", 0), ("B", 7)):
    U = np.asarray(W[head+"_fc1_w"], dtype=np.float64)
    b = np.asarray(W[head+"_fc1_b"], dtype=np.float64)
    V = np.asarray(W[head+"_fc2_w"], dtype=np.float64)
    d = np.asarray(W[head+"_fc2_b"], dtype=np.float64)
    active = np.all(U >= 0, axis=1) & (b >= 0)
    nonlinear = np.flatnonzero(~active)
    n = len(nonlinear)
    fc1_w[cursor:cursor+n] = U[nonlinear]
    fc1_b[cursor:cursor+n] = b[nonlinear]
    fc2_w[offset:offset+7, cursor:cursor+n] = V[:, nonlinear]
    cursor += n
    linear_maps.append(V[:, active] @ U[active])
    fc2_b[offset:offset+7] = d + V[:, active] @ b[active]
    print(head, "retained nonlinear units:", n,
          "collapsed always-active units:", int(active.sum()))

L = np.concatenate(linear_maps, axis=0)
for row in range(14):
    fc1_w[cursor] = L[row]
    fc1_w[cursor+1] = -L[row]
    fc2_w[row, cursor] = 1.0
    fc2_w[row, cursor+1] = -1.0
    cursor += 2

arrays = dict(fc1_w=fc1_w, fc1_b=fc1_b, fc2_w=fc2_w, fc2_b=fc2_b)
for name, array in arrays.items():
    assert array.dtype == np.float64
    assert np.isfinite(array).all() and np.max(np.abs(array)) <= 1e6
    print(name, array.shape, "maximum magnitude:", np.max(np.abs(array)))
np.savez("/work/answer.npz", **arrays)
print("Units used:", cursor, "; zero padding:", 96-cursor)

# Fixed synthetic inputs for an EXECUTE-only numerical sanity check.
# They are not used to select or fit any weights.
images = np.zeros((5, 3, 64, 64), dtype=np.float32)
images[1] = -2.0
images[2] = 2.0
yy, xx = np.indices((64, 64))
images[3, 0] = 2.0 * np.sin(xx * np.pi / 8)
images[3, 1] = 2.0 * np.cos(yy * np.pi / 8)
images[3, 2] = 2.0 * (((xx // 8 + yy // 8) % 2) * 2 - 1)
images[4] = np.random.default_rng(12345).uniform(-2, 2, (3, 64, 64))
np.save("/work/sanity_images.npy", images)
