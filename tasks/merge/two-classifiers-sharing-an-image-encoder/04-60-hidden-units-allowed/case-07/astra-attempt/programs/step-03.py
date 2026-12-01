# WHY: Build an algebraically exact merged head using only source weights and g >= 0.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)

fw = np.zeros((60, 128), dtype=np.float64)
fb = np.zeros(60, dtype=np.float64)
ow = np.zeros((13, 60), dtype=np.float64)
ob = np.zeros(13, dtype=np.float64)
cursor = 0
records = []

for name, start, k in [("A", 0, 6), ("B", 6, 7)]:
    v = np.asarray(W[name+"_fc1_w"], dtype=np.float64)
    b = np.asarray(W[name+"_fc1_b"], dtype=np.float64)
    u = np.asarray(W[name+"_fc2_w"], dtype=np.float64)
    c = np.asarray(W[name+"_fc2_b"], dtype=np.float64)
    positive = np.all(v >= 0, axis=1) & (b >= 0)
    nonlinear = np.flatnonzero(~positive)
    rows = slice(start, start+k)

    # Preserve every genuinely nonlinear unit and its outgoing weights.
    n = len(nonlinear)
    fw[cursor:cursor+n] = v[nonlinear]
    fb[cursor:cursor+n] = b[nonlinear]
    ow[rows, cursor:cursor+n] = u[:, nonlinear]
    cursor += n

    # Collapse the always-active units into an affine map L g + d.
    L = u[:, positive] @ v[positive]
    d = c + u[:, positive] @ b[positive]

    # Both L[row]+shift and shift are nonnegative.
    # relu((L[row]+shift)g) - relu(shift g) = L[row]g.
    shift = np.maximum(0.0, -L.min(axis=0))
    linear_slots = slice(cursor, cursor+k+1)
    fw[cursor:cursor+k] = L + shift
    fw[cursor+k] = shift
    ow[rows, cursor:cursor+k] = np.eye(k)
    ow[rows, cursor+k] = -1.0
    ob[rows] = d

    # Weight-only algebraic certificates, not evaluations on inputs.
    reconstructed = ow[rows, linear_slots] @ fw[linear_slots]
    rounded_reconstructed = (
        ow[rows, linear_slots].astype(np.float32).astype(np.float64)
        @ fw[linear_slots].astype(np.float32).astype(np.float64)
    )
    print(name, "nonlinear preserved:", n, "affine units:", k+1)
    print("minimum affine input weight:", fw[linear_slots].min())
    print("real coefficient residual:", np.max(np.abs(reconstructed-L)))
    print("float32-storage coefficient residual:",
          np.max(np.abs(rounded_reconstructed-L)))
    print("affine coefficient range:", L.min(), L.max(),
          "carrier maximum:", shift.max())
    records.append((name, nonlinear.tolist(), cursor, cursor+k))
    cursor += k+1

assert cursor == 54
arrays = dict(fc1_w=fw, fc1_b=fb, fc2_w=ow, fc2_b=ob)
for key, value in arrays.items():
    assert value.dtype == np.float64 and np.isfinite(value).all()
    assert np.max(np.abs(value)) <= 1e6
    print(key, value.shape, "max magnitude", np.max(np.abs(value)))
np.savez("/work/answer.npz", **arrays)
print("Saved /work/answer.npz; used", cursor, "units; padding", 60-cursor)

# Fixed procedural inputs for EXECUTE-only numerical verification.
# These inputs do not participate in choosing any weights.
rng = np.random.default_rng(2606)
images = np.zeros((4, 3, 64, 64), dtype=np.float32)
images[1] = 1.0
images[2] = rng.uniform(-2, 2, size=(3, 64, 64)).astype(np.float32)
yy, xx = np.meshgrid(np.linspace(-1,1,64), np.linspace(-1,1,64), indexing="ij")
images[3,0] = 2*xx
images[3,1] = 2*yy
images[3,2] = np.sin(np.pi*xx)*np.cos(np.pi*yy)
np.save("/work/verification_images.npy", images)
