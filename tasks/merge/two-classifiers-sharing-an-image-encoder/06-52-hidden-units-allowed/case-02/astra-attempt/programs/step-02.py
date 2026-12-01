# WHY: Construct an algebraically exact merged head on g >= 0 using only weight products and a nonnegative shared shift.
import numpy as np
from scipy.ndimage import gaussian_filter

F = np.zeros((52,128), dtype=np.float64)
b = np.zeros(52, dtype=np.float64)
V = np.zeros((16,52), dtype=np.float64)
c = np.zeros(16, dtype=np.float64)
M = np.zeros((16,128), dtype=np.float64)
cursor = 0
for t, name in enumerate(("A","B")):
    U = np.asarray(W[name+"_fc1_w"])
    d = np.asarray(W[name+"_fc1_b"])
    O = np.asarray(W[name+"_fc2_w"])
    e = np.asarray(W[name+"_fc2_b"])
    affine = np.all(U >= 0, axis=1) & (d >= 0)
    nonlinear = np.flatnonzero(~affine)
    n = len(nonlinear)
    rows = slice(t*8,(t+1)*8)
    cols = slice(cursor,cursor+n)
    F[cols] = U[nonlinear]
    b[cols] = d[nonlinear]
    V[rows,cols] = O[:,nonlinear]
    M[rows] = O[:,affine] @ U[affine]
    c[rows] = e + O[:,affine] @ d[affine]
    cursor += n

assert cursor == 35
shift = np.maximum(0.0, -M.min(axis=0))
F[35:51] = M + shift
F[51] = shift
V[:,35:51] = np.eye(16)
V[:,51] = -1.0
assert np.all(F[35:] >= 0)
assert np.all(b[35:] == 0)

answer = dict(fc1_w=F, fc1_b=b, fc2_w=V, fc2_b=c)
for k,a in answer.items():
    assert a.dtype == np.float64 and np.all(np.isfinite(a))
    assert np.max(np.abs(a)) <= 1e6
    print(k, a.shape, "max absolute value:", np.max(np.abs(a)))
print("Affine coefficient identity residual:",
      np.max(np.abs(V[:,35:] @ F[35:] - M)))
print("Minimum incoming coefficient of affine encoding:", F[35:].min())
np.savez("/work/answer.npz", **answer)

# Prepare synthetic inputs solely for an EXECUTE sanity check, not fitting.
rng = np.random.default_rng(2026)
images = np.zeros((5,3,64,64), dtype=np.float32)
images[1,0] = 2.0
images[1,1:] = -2.0
images[2] = rng.uniform(-2,2,size=(3,64,64))
smooth = gaussian_filter(rng.normal(size=(3,64,64)), sigma=(0,3,3))
images[3] = 1.9 * smooth / np.max(np.abs(smooth))
yy,xx = np.meshgrid(np.linspace(-2,2,64),np.linspace(-2,2,64),indexing="ij")
images[4] = np.stack([xx, yy, (xx+yy)/2])
np.save("/work/sanity_images.npy", images)
