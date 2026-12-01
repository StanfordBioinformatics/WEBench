# WHY: Construct an algebraically exact merge, retain every nonlinear unit, and prepare fixed numerical-check inputs without fitting.
import numpy as np

fc1_w = np.zeros((64, 128), dtype=np.float64)
fc1_b = np.zeros(64, dtype=np.float64)
fc2_w = np.zeros((14, 64), dtype=np.float64)
fc2_b = np.zeros(14, dtype=np.float64)

linear_maps = []
nonlinear_cursor = 0
output_cursor = 0
for name in ("A", "B"):
    w = W[name + "_fc1_w"]
    b = W[name + "_fc1_b"]
    v = W[name + "_fc2_w"]
    c = W[name + "_fc2_b"]
    linear = np.all(w >= 0, axis=1) & (b >= 0)
    nonlinear = np.flatnonzero(~linear)
    n, k = len(nonlinear), len(c)
    rows = slice(output_cursor, output_cursor + k)
    cols = slice(nonlinear_cursor, nonlinear_cursor + n)

    fc1_w[cols] = w[nonlinear]
    fc1_b[cols] = b[nonlinear]
    fc2_w[rows, cols] = v[:, nonlinear]
    fc2_b[rows] = c + v[:, linear] @ b[linear]
    linear_maps.append(v[:, linear] @ w[linear])

    nonlinear_cursor += n
    output_cursor += k

L = np.vstack(linear_maps)
assert nonlinear_cursor == 36
assert nonlinear_cursor + 2 * len(L) == 64
for row in range(14):
    j = nonlinear_cursor + 2 * row
    fc1_w[j] = L[row]
    fc1_w[j + 1] = -L[row]
    fc2_w[row, j] = 1.0
    fc2_w[row, j + 1] = -1.0

arrays = dict(fc1_w=fc1_w, fc1_b=fc1_b, fc2_w=fc2_w, fc2_b=fc2_b)
for key, value in arrays.items():
    assert value.dtype == np.float64
    assert np.isfinite(value).all()
    assert np.max(np.abs(value)) <= 1e6
    print(key, value.shape, "maximum magnitude", np.max(np.abs(value)))
np.savez("/work/answer.npz", **arrays)

# Coefficient audit only: each signed pair represents its row of L.
effective_L = fc2_w[:, 36::2] @ fc1_w[36::2]
print("Linear coefficient reconstruction error:", np.max(np.abs(effective_L - L)))
print("Retained nonlinear units:", nonlinear_cursor)

rng = np.random.default_rng(917)
probes = np.zeros((5, 3, 64, 64), dtype=np.float32)
probes[1] = 2.0
probes[2] = -2.0
grid = np.linspace(-2.0, 2.0, 64, dtype=np.float32)
probes[3, 0] = grid[None, :]
probes[3, 1] = grid[:, None]
probes[3, 2] = (grid[:, None] + grid[None, :]) / 2
probes[4] = rng.uniform(-2, 2, (3, 64, 64)).astype(np.float32)
np.save("/work/numerical_probes.npy", probes)
