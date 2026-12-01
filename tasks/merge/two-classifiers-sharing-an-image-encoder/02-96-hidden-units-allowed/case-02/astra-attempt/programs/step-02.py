# WHY: Construct an algebraically exact merged head from weights only, and prepare
# synthetic inputs for an EXECUTE-only numerical check. No behavior is used to fit weights.
import numpy as np
import os, json
os.makedirs("/work", exist_ok=True)

fc1_w = np.zeros((96, 128), dtype=np.float64)
fc1_b = np.zeros(96, dtype=np.float64)
fc2_w = np.zeros((16, 96), dtype=np.float64)
fc2_b = np.zeros(16, dtype=np.float64)
L = np.zeros((16, 128), dtype=np.float64)

cursor = 0
counts = {}
for name, offset in [("A", 0), ("B", 8)]:
    U = np.asarray(W[name + "_fc1_w"], dtype=np.float64)
    b = np.asarray(W[name + "_fc1_b"], dtype=np.float64)
    V = np.asarray(W[name + "_fc2_w"], dtype=np.float64)
    c = np.asarray(W[name + "_fc2_b"], dtype=np.float64)
    linear = np.all(U >= 0, axis=1) & (b >= 0)
    idx = np.flatnonzero(~linear)
    n = len(idx)
    fc1_w[cursor:cursor+n] = U[idx]
    fc1_b[cursor:cursor+n] = b[idx]
    fc2_w[offset:offset+8, cursor:cursor+n] = V[:, idx]
    L[offset:offset+8] = V[:, linear] @ U[linear]
    fc2_b[offset:offset+8] = c + V[:, linear] @ b[linear]
    counts[name] = {"linear": int(linear.sum()), "retained": n}
    cursor += n

nonlinear_units = cursor
for row in range(16):
    fc1_w[cursor] = L[row]
    fc1_w[cursor+1] = -L[row]
    fc2_w[row, cursor] = 1.0
    fc2_w[row, cursor+1] = -1.0
    cursor += 2

arrays = dict(fc1_w=fc1_w, fc1_b=fc1_b, fc2_w=fc2_w, fc2_b=fc2_b)
for name, a in arrays.items():
    assert a.dtype == np.float64 and np.isfinite(a).all()
    assert np.max(np.abs(a)) <= 1e6
np.savez("/work/answer.npz", **arrays)

# Synthetic image generation only; no network computation here.
rng = np.random.default_rng(1547)
yy, xx = np.mgrid[-1:1:64j, -1:1:64j]
images = np.zeros((5, 3, 64, 64), dtype=np.float32)
images[1] = rng.uniform(-2, 2, size=(3,64,64))
images[2] = np.stack([1.5*xx, 1.5*yy, np.sin(3*np.pi*xx)*np.cos(2*np.pi*yy)])
coarse = rng.uniform(-1.8, 1.8, size=(3,8,8))
images[3] = np.repeat(np.repeat(coarse, 8, axis=1), 8, axis=2)
images[4] = np.stack([
    1.7*np.sin(6*np.pi*xx),
    1.4*np.cos(5*np.pi*yy),
    1.6*np.sin(4*np.pi*(xx+yy))
])
np.save("/work/probe_images.npy", images)
print("Counts:", counts)
print("Used units:", cursor, "nonlinear:", nonlinear_units, "unused:", 96-cursor)
print("Max magnitudes:", {name: float(np.max(np.abs(a))) for name,a in arrays.items()})
print("Saved /work/answer.npz and five synthetic probe images.")
