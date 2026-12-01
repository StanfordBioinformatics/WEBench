# WHY: Construct an algebraically equivalent merged head directly from weights, without fitting or running a network.
import numpy as np

D = np.load("/work/source_weights.npz")
fc1_w = np.zeros((128, 128), dtype=np.float64)
fc1_b = np.zeros(128, dtype=np.float64)
fc2_w = np.zeros((18, 128), dtype=np.float64)
fc2_b = np.zeros(18, dtype=np.float64)
linear = np.zeros((18, 128), dtype=np.float64)

cursor = 0
for name, row0 in [("A", 0), ("B", 9)]:
    U = D[name+"_fc1_w"]
    b = D[name+"_fc1_b"]
    V = D[name+"_fc2_w"]
    d = D[name+"_fc2_b"]
    active = (U.min(axis=1) >= 0) & (b >= 0)
    nonlinear = np.flatnonzero(~active)
    n = len(nonlinear)
    fc1_w[cursor:cursor+n] = U[nonlinear]
    fc1_b[cursor:cursor+n] = b[nonlinear]
    fc2_w[row0:row0+9, cursor:cursor+n] = V[:, nonlinear]
    linear[row0:row0+9] = V[:, active] @ U[active]
    fc2_b[row0:row0+9] = d + V[:, active] @ b[active]
    print(name, "retained nonlinear units:", n, "affine source units:", int(active.sum()))
    cursor += n

nonlinear_count = cursor
for row in range(18):
    fc1_w[cursor] = linear[row]
    fc1_w[cursor+1] = -linear[row]
    fc2_w[row, cursor] = 1.0
    fc2_w[row, cursor+1] = -1.0
    cursor += 2

# Verify the symbolic signed-pair coefficients, not outputs on any input.
reconstructed = np.zeros_like(linear)
for row in range(18):
    i = nonlinear_count + 2*row
    assert np.array_equal(fc1_w[i+1], -fc1_w[i])
    reconstructed[row] = fc1_w[i]
print("Affine coefficient reconstruction error:", np.max(np.abs(reconstructed-linear)))
print("Used units:", cursor, "zero padding units:", 128-cursor)
arrays = dict(fc1_w=fc1_w, fc1_b=fc1_b, fc2_w=fc2_w, fc2_b=fc2_b)
for k,v in arrays.items():
    assert v.dtype == np.float64 and np.isfinite(v).all()
    assert np.max(np.abs(v)) <= 1e6
    print(k, v.shape, "maximum absolute entry:", np.max(np.abs(v)))
np.savez("/work/answer.npz", **arrays)

# Prepare synthetic inputs solely for an EXECUTE arithmetic sanity check.
# These images are not used to choose or fit any weights.
images = np.zeros((5, 3, 64, 64), dtype=np.float32)
images[1] = -2.0
images[2] = 2.0
yy, xx = np.mgrid[:64, :64]
images[3, 0] = 1.5*np.sin(2*np.pi*xx/32)
images[3, 1] = 1.5*np.cos(2*np.pi*yy/48)
images[3, 2] = 1.5*np.sin(2*np.pi*(xx+yy)/64)
images[4] = np.random.default_rng(8128).uniform(-2, 2, (3,64,64))
np.save("/work/sanity_images.npy", images)
