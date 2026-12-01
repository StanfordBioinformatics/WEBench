# WHY: Build an exact algebraic merge using nonnegative pooled features, without fitting or running a network.
import numpy as np
from scipy.ndimage import gaussian_filter
import json

fw = np.zeros((52,128), dtype=np.float64)
fb = np.zeros(52, dtype=np.float64)
vw = np.zeros((15,52), dtype=np.float64)
vb = np.zeros(15, dtype=np.float64)
L = np.zeros((15,128), dtype=np.float64)
cursor = 0
summary = {}

for name, start, stop in [("A",0,7), ("B",7,15)]:
    U = np.asarray(W[name+"_fc1_w"], dtype=np.float64)
    b = np.asarray(W[name+"_fc1_b"], dtype=np.float64)
    V = np.asarray(W[name+"_fc2_w"], dtype=np.float64)
    c = np.asarray(W[name+"_fc2_b"], dtype=np.float64)
    linear = (U.min(axis=1) >= 0) & (b >= 0)
    other = ~linear
    count = int(other.sum())
    fw[cursor:cursor+count] = U[other]
    fb[cursor:cursor+count] = b[other]
    vw[start:stop,cursor:cursor+count] = V[:,other]
    L[start:stop] = V[:,linear] @ U[linear]
    vb[start:stop] = c + V[:,linear] @ b[linear]
    summary[name] = {"linear": int(linear.sum()), "retained": count}
    cursor += count

assert cursor == 33
# L+s and s are nonnegative, so their ReLUs are identities for every g >= 0.
shift = np.maximum(0.0, -L.min(axis=0))
fw[cursor:cursor+15] = L + shift
fw[cursor+15] = shift
vw[:,cursor:cursor+15] = np.eye(15)
vw[:,cursor+15] = -1.0

residual = np.max(np.abs(vw[:,cursor:] @ fw[cursor:] - L))
assert fw[cursor:].min() >= 0
arrays = dict(fc1_w=fw, fc1_b=fb, fc2_w=vw, fc2_b=vb)
for a in arrays.values():
    assert a.dtype == np.float64 and np.isfinite(a).all()
    assert np.abs(a).max() <= 1e6
np.savez("/work/answer.npz", **arrays)
summary.update(used_units=49, padding_units=3,
               affine_weight_identity_residual=float(residual),
               maximum_submitted_magnitude=float(max(np.abs(a).max() for a in arrays.values())))
with open("/work/design_summary.json","w") as f:
    json.dump(summary,f,indent=2)
print(json.dumps(summary,indent=2))

# Fixed synthetic inputs for a later EXECUTE sanity check, not for weight selection.
rng = np.random.default_rng(7)
images = np.zeros((5,3,64,64), dtype=np.float32)
images[1] = 1.0
ramp = np.linspace(-2,2,64,dtype=np.float32)
images[2,0] = ramp[None,:]
images[2,1] = ramp[:,None]
images[2,2] = (ramp[:,None]+ramp[None,:])/2
smooth = gaussian_filter(rng.standard_normal((3,64,64)), sigma=(0,3,3))
images[3] = np.clip(smooth * 4,-2,2)
images[4] = rng.uniform(-2,2,(3,64,64))
np.save("/work/sanity_images.npy",images)
print("Saved /work/answer.npz and five synthetic sanity-check images.")
