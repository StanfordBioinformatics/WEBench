# WHY: Construct an exact weight-only merge, then create synthetic inputs solely
# for checking the already-built candidate through EXECUTE (not for fitting).
import numpy as np

fc1_w = np.zeros((64, 128), dtype=np.float64)
fc1_b = np.zeros(64, dtype=np.float64)
fc2_w = np.zeros((13, 64), dtype=np.float64)
fc2_b = np.zeros(13, dtype=np.float64)
L = np.zeros((13, 128), dtype=np.float64)

unit = 0
row = 0
for s in ("A", "B"):
    U = np.asarray(W[s+"_fc1_w"], dtype=np.float64)
    b = np.asarray(W[s+"_fc1_b"], dtype=np.float64)
    V = np.asarray(W[s+"_fc2_w"], dtype=np.float64)
    d = np.asarray(W[s+"_fc2_b"], dtype=np.float64)
    linear = np.all(U >= 0, axis=1) & (b >= 0)
    other = np.flatnonzero(~linear)
    k, n = V.shape[0], len(other)

    fc1_w[unit:unit+n] = U[other]
    fc1_b[unit:unit+n] = b[other]
    fc2_w[row:row+k, unit:unit+n] = V[:,other]
    L[row:row+k] = V[:,linear] @ U[linear]
    fc2_b[row:row+k] = d + V[:,linear] @ b[linear]
    unit += n
    row += k

nonlinear_count = unit
c = np.maximum(0.0, -np.min(L, axis=0))
P = L + c[None, :]
assert np.all(P >= 0) and np.all(c >= 0)
fc1_w[unit:unit+13] = P
fc2_w[:,unit:unit+13] = np.eye(13)
unit += 13
fc1_w[unit] = c
fc2_w[:,unit] = -1.0
unit += 1
assert unit <= 64

arrays = dict(fc1_w=fc1_w, fc1_b=fc1_b, fc2_w=fc2_w, fc2_b=fc2_b)
for name, a in arrays.items():
    assert a.dtype == np.float64 and np.isfinite(a).all()
    assert np.max(np.abs(a)) <= 1e6
np.savez("/work/answer.npz", **arrays)

print("Nonlinear units:", nonlinear_count)
print("Total used units:", unit, "; zero padding:", 64-unit)
print("Weight-only affine identity maximum residual:",
      np.max(np.abs(P-c[None,:]-L)))
for name, a in arrays.items():
    print(name, a.shape, "maximum magnitude", np.max(np.abs(a)))

rng = np.random.default_rng(6106)
images = np.zeros((5,3,64,64), dtype=np.float32)
images[1] = rng.uniform(-2, 2, size=(3,64,64))
yy, xx = np.mgrid[:64,:64]
images[2,0] = 4*xx/63-2
images[2,1] = 4*yy/63-2
images[2,2] = 2*np.sin(xx/7)*np.cos(yy/9)
images[3] = 1.5
images[4,0] = 2*((xx//8 + yy//8)%2)-1
images[4,1] = 2*np.sin(xx/3)
images[4,2] = 2*np.cos(yy/5)
np.save("/work/verification_images.npy", images)
