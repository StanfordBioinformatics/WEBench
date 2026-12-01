# WHY: Construct an algebraically equivalent merged head using weight products only.
# Nonnegative source units are linear because the trunk guarantees g >= 0.
import numpy as np

Unew = np.zeros((64, 128), dtype=np.float64)
bnew = np.zeros(64, dtype=np.float64)
Vnew = np.zeros((15, 64), dtype=np.float64)
cnew = np.zeros(15, dtype=np.float64)
cursor = 0
records = []

# Preserve all units not certified to be linear on the nonnegative orthant.
for name, offset, k in (("A", 0, 7), ("B", 7, 8)):
    U = np.asarray(W[name+"_fc1_w"])
    b = np.asarray(W[name+"_fc1_b"])
    V = np.asarray(W[name+"_fc2_w"])
    c = np.asarray(W[name+"_fc2_b"])
    linear = np.all(U >= 0, axis=1) & (b >= 0)
    nonlinear = np.flatnonzero(~linear)
    n = len(nonlinear)
    Unew[cursor:cursor+n] = U[nonlinear]
    bnew[cursor:cursor+n] = b[nonlinear]
    Vnew[offset:offset+k, cursor:cursor+n] = V[:, nonlinear]
    cursor += n
    L = V[:, linear] @ U[linear]
    d = c + V[:, linear] @ b[linear]
    records.append((offset, k, L, d))
    print(name, "retained nonlinear:", n, "folded linear:", int(linear.sum()))

# Each row L_r g is relu(L_r g) - relu(-L_r g).
for offset, k, L, d in records:
    cnew[offset:offset+k] = d
    for r in range(k):
        Unew[cursor] = L[r]
        Unew[cursor+1] = -L[r]
        Vnew[offset+r, cursor] = 1.0
        Vnew[offset+r, cursor+1] = -1.0
        cursor += 2

assert cursor == 63
arrays = dict(fc1_w=Unew, fc1_b=bnew, fc2_w=Vnew, fc2_b=cnew)
for key, value in arrays.items():
    assert value.dtype == np.float64
    assert np.isfinite(value).all() and np.max(np.abs(value)) <= 1e6
    print(key, value.shape, "max magnitude", float(np.max(np.abs(value))))
np.savez("/work/answer.npz", **arrays)

# Fixed synthetic probes for an EXECUTE-only numerical check, not fitting.
rng = np.random.default_rng(7)
images = np.zeros((5, 3, 64, 64), dtype=np.float32)
images[1] = -2.0
images[2] = 2.0
images[3] = rng.uniform(-2, 2, size=(3, 64, 64))
yy, xx = np.mgrid[-1:1:64j, -1:1:64j]
images[4, 0] = 2*xx
images[4, 1] = 2*yy
images[4, 2] = np.cos(np.pi*xx)*np.sin(np.pi*yy)
np.save("/work/probes.npy", images)
print("Saved head with 63 used units and 1 zero unit, plus five synthetic probes.")
