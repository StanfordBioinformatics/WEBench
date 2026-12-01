# WHY: Construct an algebraically equivalent merged head from weights alone.
# Nonnegative fc1 rows are affine on g >= 0; signed ReLU pairs implement their combined linear maps.
import numpy as np
from scipy.ndimage import gaussian_filter

fw = np.zeros((64,128), dtype=np.float64)
fb = np.zeros(64, dtype=np.float64)
ow = np.zeros((15,64), dtype=np.float64)
ob = np.zeros(15, dtype=np.float64)
linear_map = np.zeros((15,128), dtype=np.float64)
cursor = 0

for name, start, count in (("A",0,7), ("B",7,8)):
    V = np.asarray(W[name+"_fc1_w"], dtype=np.float64)
    b = np.asarray(W[name+"_fc1_b"], dtype=np.float64)
    U = np.asarray(W[name+"_fc2_w"], dtype=np.float64)
    c = np.asarray(W[name+"_fc2_b"], dtype=np.float64)
    affine = (V.min(axis=1) >= 0) & (b >= 0)
    nonlinear = np.flatnonzero(~affine)
    n = len(nonlinear)
    fw[cursor:cursor+n] = V[nonlinear]
    fb[cursor:cursor+n] = b[nonlinear]
    ow[start:start+count, cursor:cursor+n] = U[:,nonlinear]
    linear_map[start:start+count] = U[:,affine] @ V[affine]
    ob[start:start+count] = c + U[:,affine] @ b[affine]
    cursor += n

nonlinear_count = cursor
for r in range(15):
    fw[cursor] = linear_map[r]
    fw[cursor+1] = -linear_map[r]
    ow[r,cursor] = 1.
    ow[r,cursor+1] = -1.
    cursor += 2

assert cursor == 63
arrays = dict(fc1_w=fw, fc1_b=fb, fc2_w=ow, fc2_b=ob)
for v in arrays.values():
    assert v.dtype == np.float64 and np.isfinite(v).all()
    assert np.max(np.abs(v)) <= 1e6
np.savez("/work/answer.npz", **arrays)
print("Retained nonlinear units:", nonlinear_count)
print("Signed-pair units:", cursor-nonlinear_count, "Unused units:", 64-cursor)
print("Maximum absolute entries:", {k: float(np.abs(v).max()) for k,v in arrays.items()})
print("Signed-pair weight reconstruction residual:",
      np.max(np.abs(ow[:,nonlinear_count:] @ fw[nonlinear_count:] / 2 - linear_map)))

# Generate diagnostic inputs only; no network is evaluated here and no weights are fitted.
rng = np.random.default_rng(1707)
images = np.zeros((5,3,64,64), dtype=np.float32)
images[1] = rng.uniform(-2,2,size=(3,64,64)).astype(np.float32)
axis = np.linspace(-2,2,64,dtype=np.float32)
images[2,0] = axis[None,:]
images[2,1] = axis[:,None]
images[2,2] = (images[2,0]+images[2,1])/2
smooth = gaussian_filter(rng.normal(size=(3,64,64)), sigma=(0,5,5))
images[3] = (smooth / np.max(np.abs(smooth)) * 2).astype(np.float32)
images[4] = 2
np.save("/work/diagnostic_inputs.npy", images)
print("Saved answer and five synthetic diagnostic images.")
