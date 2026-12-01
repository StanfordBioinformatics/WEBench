# WHY: Construct an algebraically equivalent merged head from weights alone.
# Also prepare synthetic inputs for an independent EXECUTE numerical check.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
fc1_w = np.zeros((128, 128), dtype=np.float64)
fc1_b = np.zeros(128, dtype=np.float64)
fc2_w = np.zeros((15, 128), dtype=np.float64)
fc2_b = np.zeros(15, dtype=np.float64)
linear_map = np.zeros((15, 128), dtype=np.float64)

cursor = 0
offset = 0
for name in ["A", "B"]:
    iw = W[name + "_fc1_w"]
    ib = W[name + "_fc1_b"]
    ow = W[name + "_fc2_w"]
    ob = W[name + "_fc2_b"]
    k = ow.shape[0]
    linear = np.all(iw >= 0, axis=1) & (ib >= 0)
    nonlinear = np.flatnonzero(~linear)
    n = len(nonlinear)
    fc1_w[cursor:cursor+n] = iw[nonlinear]
    fc1_b[cursor:cursor+n] = ib[nonlinear]
    fc2_w[offset:offset+k, cursor:cursor+n] = ow[:, nonlinear]
    linear_map[offset:offset+k] = ow[:, linear] @ iw[linear]
    fc2_b[offset:offset+k] = ob + ow[:, linear] @ ib[linear]
    cursor += n
    offset += k

nonlinear_count = cursor
for row in range(15):
    fc1_w[cursor] = linear_map[row]
    fc1_w[cursor+1] = -linear_map[row]
    fc2_w[row, cursor] = 1.0
    fc2_w[row, cursor+1] = -1.0
    cursor += 2

arrays = dict(fc1_w=fc1_w, fc1_b=fc1_b, fc2_w=fc2_w, fc2_b=fc2_b)
for key, a in arrays.items():
    assert a.dtype == np.float64
    assert np.isfinite(a).all() and np.max(np.abs(a)) <= 1e6
    print(key, a.shape, "maximum magnitude", float(np.max(np.abs(a))))
np.savez("/work/answer.npz", **arrays)

# Weight-only verification of the signed-pair representation.
reconstructed = 0.5 * (
    fc2_w[:, nonlinear_count:cursor] @ fc1_w[nonlinear_count:cursor]
)
print("Nonlinear units retained:", nonlinear_count)
print("Total units used:", cursor, "; zero units:", 128-cursor)
print("Linear-map coefficient residual:",
      float(np.max(np.abs(reconstructed - linear_map))))

# Synthetic inputs are generated without evaluating any network.
rng = np.random.default_rng(2026)
images = np.zeros((5, 3, 64, 64), dtype=np.float32)
images[1] = 0.8
images[2] = rng.uniform(-2, 2, size=(3, 64, 64))
coarse = rng.uniform(-2, 2, size=(3, 8, 8))
images[3] = np.repeat(np.repeat(coarse, 8, axis=1), 8, axis=2)
y, x = np.mgrid[-1:1:64j, -1:1:64j]
images[4] = np.stack([1.5*x, 1.5*y, np.sin(6*x)*np.cos(5*y)])
np.save("/work/verification_images.npy", images)
print("Saved /work/answer.npz and five synthetic verification images.")
