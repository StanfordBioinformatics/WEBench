# WHY: Build an exact weight-only merge. For g >= 0, adding a shared nonnegative shift to each linear output makes it ReLU-safe; one extra unit subtracts that shift.
import numpy as np

S = np.load("/work/source_weights.npz")
fw = np.zeros((64, 128), dtype=np.float64)
fb = np.zeros(64, dtype=np.float64)
ow = np.zeros((16, 64), dtype=np.float64)
ob = np.zeros(16, dtype=np.float64)
L = np.zeros((16, 128), dtype=np.float64)

cursor = 0
for p, start in (("A", 0), ("B", 8)):
    v, b = S[p+"_fc1_w"], S[p+"_fc1_b"]
    c, d = S[p+"_fc2_w"], S[p+"_fc2_b"]
    linear = np.all(v >= 0, axis=1) & (b >= 0)
    other = np.flatnonzero(~linear)
    n = len(other)
    fw[cursor:cursor+n] = v[other]
    fb[cursor:cursor+n] = b[other]
    ow[start:start+8, cursor:cursor+n] = c[:, other]
    L[start:start+8] = c[:, linear] @ v[linear]
    ob[start:start+8] = d + c[:, linear] @ b[linear]
    cursor += n

shift = np.maximum(0.0, -L.min(axis=0))
fw[cursor:cursor+16] = L + shift
ow[:, cursor:cursor+16] = np.eye(16)
fw[cursor+16] = shift
ow[:, cursor+16] = -1.0

assert cursor + 17 <= 64
assert np.all(fw[cursor:cursor+17] >= 0)
residual = np.max(np.abs(
    fw[cursor:cursor+16] - fw[cursor+16] - L
))
arrays = dict(fc1_w=fw, fc1_b=fb, fc2_w=ow, fc2_b=ob)
for a in arrays.values():
    assert a.dtype == np.float64
    assert np.isfinite(a).all() and np.max(np.abs(a)) <= 1e6
np.savez("/work/answer.npz", **arrays)

print("Nonlinear units:", cursor)
print("Linear representation units:", 17)
print("Zero padding units:", 64-cursor-17)
print("Weight-level algebraic residual:", residual)
print("Largest submitted magnitude:", max(np.max(np.abs(a)) for a in arrays.values()))

# Procedural inputs for a fixed validation only; no network is evaluated here.
rng = np.random.default_rng(2026)
images = np.zeros((5, 3, 64, 64), dtype=np.float64)
images[1] = -2.0
images[2] = 2.0
xx, yy = np.meshgrid(np.linspace(-2, 2, 64), np.linspace(-2, 2, 64))
images[3] = np.stack([xx, yy, (xx+yy)/2])
images[4] = rng.uniform(-2, 2, size=(3, 64, 64))
np.save("/work/validation_images.npy", images)
