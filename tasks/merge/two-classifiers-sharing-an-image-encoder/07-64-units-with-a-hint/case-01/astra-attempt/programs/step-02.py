# WHY: Construct an algebraic merge from weights alone; no behavioral fitting.
import numpy as np

F = np.zeros((64,128), dtype=np.float64)
b = np.zeros(64, dtype=np.float64)
V = np.zeros((15,64), dtype=np.float64)
c = np.zeros(15, dtype=np.float64)
L = np.zeros((15,128), dtype=np.float64)

cursor = 0
offset = 0
for name, k in [("A",9), ("B",6)]:
    U = np.asarray(W[name+"_fc1_w"], dtype=np.float64)
    d = np.asarray(W[name+"_fc1_b"], dtype=np.float64)
    T = np.asarray(W[name+"_fc2_w"], dtype=np.float64)
    e = np.asarray(W[name+"_fc2_b"], dtype=np.float64)
    linear = np.all(U >= 0, axis=1) & (d >= 0)
    nonlinear = np.flatnonzero(~linear)
    n = len(nonlinear)
    rows = slice(offset, offset+k)
    cols = slice(cursor, cursor+n)
    F[cols] = U[nonlinear]
    b[cols] = d[nonlinear]
    V[rows,cols] = T[:,nonlinear]
    L[rows] = T[:,linear] @ U[linear]
    c[rows] = e + T[:,linear] @ d[linear]
    assert np.array_equal(F[cols], U[nonlinear])
    assert np.array_equal(b[cols], d[nonlinear])
    assert np.array_equal(V[rows,cols], T[:,nonlinear])
    cursor += n
    offset += k

nonlinear_count = cursor
for row in range(15):
    F[cursor] = np.maximum(L[row], 0)
    F[cursor+1] = np.maximum(-L[row], 0)
    V[row,cursor] = 1
    V[row,cursor+1] = -1
    cursor += 2

assert cursor == 63
assert np.all(F[nonlinear_count:] >= 0)
reconstructed_L = V[:,nonlinear_count:] @ F[nonlinear_count:]
print("Weight-only linear reconstruction error:",
      np.max(np.abs(reconstructed_L-L)))
arrays = dict(fc1_w=F, fc1_b=b, fc2_w=V, fc2_b=c)
for key, value in arrays.items():
    assert value.dtype == np.float64
    assert np.all(np.isfinite(value))
    assert np.max(np.abs(value)) <= 1e6
    print(key, value.shape, "max magnitude", np.max(np.abs(value)))
np.savez("/work/answer.npz", **arrays)
print("Retained nonlinear units:", nonlinear_count, "; total used:", cursor)

# Fixed synthetic inputs solely for a subsequent EXECUTE numerical sanity check.
rng = np.random.default_rng(2026)
images = np.zeros((5,3,64,64), dtype=np.float32)
images[1] = -2
images[2] = 2
images[3] = rng.uniform(-2,2,size=(3,64,64))
yy, xx = np.meshgrid(np.linspace(-1,1,64),
                     np.linspace(-1,1,64), indexing="ij")
images[4,0] = 2*xx
images[4,1] = 2*yy
images[4,2] = np.sin(np.pi*xx)*np.cos(np.pi*yy)
np.save("/work/sanity_inputs.npy", images)
