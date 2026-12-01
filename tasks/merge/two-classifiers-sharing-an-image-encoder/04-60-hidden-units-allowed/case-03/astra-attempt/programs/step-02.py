# WHY: Construct an algebraically equivalent head on g >= 0 using only weight products.
import numpy as np
S = np.load("/work/source_weights.npz")
F = np.zeros((60,128), dtype=np.float64)
b = np.zeros(60, dtype=np.float64)
O = np.zeros((15,60), dtype=np.float64)
c = np.zeros(15, dtype=np.float64)
cursor = 0
for name, offset, k in (("A",0,7),("B",7,8)):
    U, ub = S[name+"_fc1_w"], S[name+"_fc1_b"]
    V, vb = S[name+"_fc2_w"], S[name+"_fc2_b"]
    active = (U.min(axis=1) >= 0) & (ub >= 0)
    nonlinear = np.flatnonzero(~active)
    n = len(nonlinear)
    F[cursor:cursor+n] = U[nonlinear]
    b[cursor:cursor+n] = ub[nonlinear]
    O[offset:offset+k, cursor:cursor+n] = V[:,nonlinear]
    cursor += n

    L = V[:,active] @ U[active]
    d = vb + V[:,active] @ ub[active]
    shift = np.maximum(0.0, -L.min(axis=0))
    F[cursor:cursor+k] = L + shift
    O[offset:offset+k, cursor:cursor+k] = np.eye(k)
    F[cursor+k] = shift
    O[offset:offset+k, cursor+k] = -1.0
    c[offset:offset+k] = d
    assert np.all(F[cursor:cursor+k+1] >= 0)

    effective = F[cursor:cursor+k] - F[cursor+k]
    effective32 = (F[cursor:cursor+k].astype(np.float32).astype(np.float64)
                   - F[cursor+k].astype(np.float32).astype(np.float64))
    print(name, "nonlinear units",n,"affine units",k+1)
    print("affine weight range",float(L.min()),float(L.max()),
          "shift max",float(shift.max()),"bias range",float(d.min()),float(d.max()))
    print("coefficient residual, double",float(np.max(np.abs(effective-L))),
          "after float32 storage",float(np.max(np.abs(effective32-L))))
    cursor += k+1

assert cursor == 53
out = dict(fc1_w=F, fc1_b=b, fc2_w=O, fc2_b=c)
for a in out.values():
    assert a.dtype == np.float64 and np.isfinite(a).all() and np.abs(a).max() <= 1e6
np.savez("/work/answer.npz", **out)
print("Saved /work/answer.npz; used",cursor,"units; padded",60-cursor,"with zeros.")

# Five synthetic images for an EXECUTE-only numerical sanity check, not fitting.
rng = np.random.default_rng(271828)
images = np.zeros((5,3,64,64), dtype=np.float32)
images[1] = -2.0
images[2] = 2.0
images[3] = rng.uniform(-2,2,(3,64,64)).astype(np.float32)
from scipy.ndimage import zoom
lowres = rng.uniform(-2,2,(3,8,8))
images[4] = np.clip(zoom(lowres,(1,8,8),order=1),-2,2).astype(np.float32)
np.save("/work/sanity_images.npy",images)
