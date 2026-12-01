# WHY: Construct an algebraically equivalent merged head from weights only.
# Generate separate synthetic inputs solely for an EXECUTE numerical sanity check.
import os
import numpy as np
os.makedirs("/work", exist_ok=True)

fw = np.zeros((96, 128), dtype=np.float64)
fb = np.zeros(96, dtype=np.float64)
ow = np.zeros((18, 96), dtype=np.float64)
ob = np.zeros(18, dtype=np.float64)

cursor = 0
maps = []
for name, offset in (("A", 0), ("B", 9)):
    U = np.asarray(W[name+"_fc1_w"], dtype=np.float64)
    b = np.asarray(W[name+"_fc1_b"], dtype=np.float64)
    V = np.asarray(W[name+"_fc2_w"], dtype=np.float64)
    c = np.asarray(W[name+"_fc2_b"], dtype=np.float64)
    linear = np.all(U >= 0, axis=1) & (b >= 0)
    nonlinear = np.flatnonzero(~linear)

    n = len(nonlinear)
    fw[cursor:cursor+n] = U[nonlinear]
    fb[cursor:cursor+n] = b[nonlinear]
    ow[offset:offset+9, cursor:cursor+n] = V[:, nonlinear]
    cursor += n

    M = V[:, linear] @ U[linear]
    ob[offset:offset+9] = c + V[:, linear] @ b[linear]
    maps.append((offset, M))

for offset, M in maps:
    for row in range(9):
        # relu(t) - relu(-t) = t for every real t.
        fw[cursor] = M[row]
        fw[cursor+1] = -M[row]
        ow[offset+row, cursor] = 1.0
        ow[offset+row, cursor+1] = -1.0
        cursor += 2

arrays = dict(fc1_w=fw, fc1_b=fb, fc2_w=ow, fc2_b=ob)
assert cursor == 70
for k, a in arrays.items():
    assert a.dtype == np.float64 and np.isfinite(a).all()
    assert np.max(np.abs(a)) <= 1e6
    print(k, a.shape, "max magnitude", float(np.max(np.abs(a))))
np.savez("/work/answer.npz", **arrays)
print("Used units:", cursor, "; zero padding:", 96-cursor)

# These images are not used to choose or fit any submitted weights.
rng = np.random.default_rng(8)
images = np.zeros((5, 3, 64, 64), dtype=np.float32)
images[1] = -2.0
images[2] = 2.0
images[3] = rng.uniform(-2, 2, (3, 64, 64))
yy, xx = np.mgrid[:64, :64]
images[4, 0] = 2*np.sin(xx/7.0)
images[4, 1] = 2*np.cos(yy/9.0)
images[4, 2] = np.sin((xx+yy)/5.0)
np.save("/work/sanity.npy", images)
print("Saved /work/answer.npz and five synthetic sanity-check images.")
