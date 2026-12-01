# WHY: Construct an algebraically equivalent merged head from weights only;
# generate fixed synthetic images solely for an EXECUTE numerical diagnostic.
import numpy as np

fw = np.zeros((128, 128), dtype=np.float64)
fb = np.zeros(128, dtype=np.float64)
vw = np.zeros((16, 128), dtype=np.float64)
vb = np.zeros(16, dtype=np.float64)
linear = np.zeros((16, 128), dtype=np.float64)
cursor = 0

for name, offset in (("A", 0), ("B", 8)):
    U = np.asarray(W[name+"_fc1_w"], dtype=np.float64)
    b = np.asarray(W[name+"_fc1_b"], dtype=np.float64)
    V = np.asarray(W[name+"_fc2_w"], dtype=np.float64)
    c = np.asarray(W[name+"_fc2_b"], dtype=np.float64)
    active = (U.min(axis=1) >= 0) & (b >= 0)
    nonlinear = np.flatnonzero(~active)
    n = len(nonlinear)
    fw[cursor:cursor+n] = U[nonlinear]
    fb[cursor:cursor+n] = b[nonlinear]
    vw[offset:offset+8, cursor:cursor+n] = V[:, nonlinear]
    linear[offset:offset+8] = V[:, active] @ U[active]
    vb[offset:offset+8] = c + V[:, active] @ b[active]
    cursor += n

retained = cursor
for row in range(16):
    fw[cursor] = linear[row]
    fw[cursor+1] = -linear[row]
    vw[row, cursor] = 1.0
    vw[row, cursor+1] = -1.0
    cursor += 2

arrays = dict(fc1_w=fw, fc1_b=fb, fc2_w=vw, fc2_b=vb)
for x in arrays.values():
    assert x.dtype == np.float64
    assert np.isfinite(x).all() and np.max(np.abs(x)) <= 1e6
np.savez("/work/answer.npz", **arrays)
print("Retained nonlinear units:", retained)
print("Total used units:", cursor, "; zero padding units:", 128-cursor)
print("Maximum submitted magnitude:", max(np.abs(x).max() for x in arrays.values()))

rng = np.random.default_rng(202601)
pixels = np.empty((5, 3, 64, 64), dtype=np.uint8)
pixels[0] = 0
pixels[1] = 128
pixels[2] = 255
ramp = np.rint(np.linspace(0, 255, 64)).astype(np.uint8)
pixels[3, 0] = np.broadcast_to(ramp[None, :], (64, 64))
pixels[3, 1] = np.broadcast_to(ramp[:, None], (64, 64))
pixels[3, 2] = 128
pixels[4] = rng.integers(0, 256, size=(3, 64, 64), dtype=np.uint8)
images = (pixels.astype(np.float32) / 255.0 - 0.5) / 0.25
np.save("/work/diagnostic_images.npy", images)
