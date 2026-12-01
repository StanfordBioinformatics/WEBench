# WHY: Construct an exact algebraic merge on g >= 0, without fitting or evaluating a network.
import numpy as np

F = np.zeros((52,128), dtype=np.float64)
fb = np.zeros(52, dtype=np.float64)
V = np.zeros((14,52), dtype=np.float64)
vb = np.zeros(14, dtype=np.float64)
cursor = 0

for name, row0, K in [("A",0,8), ("B",8,6)]:
    U = np.asarray(W[name+"_fc1_w"], dtype=np.float64)
    b = np.asarray(W[name+"_fc1_b"], dtype=np.float64)
    O = np.asarray(W[name+"_fc2_w"], dtype=np.float64)
    d = np.asarray(W[name+"_fc2_b"], dtype=np.float64)
    linear = (U.min(axis=1) >= 0) & (b >= 0)
    nonlinear = ~linear
    n = int(nonlinear.sum())
    rows = slice(row0, row0+K)

    # Retain every potentially nonlinear unit unchanged.
    F[cursor:cursor+n] = U[nonlinear]
    fb[cursor:cursor+n] = b[nonlinear]
    V[rows, cursor:cursor+n] = O[:,nonlinear]
    cursor += n

    # The nonnegative source units contribute L g + c.
    L = O[:,linear] @ U[linear]
    c = O[:,linear] @ b[linear] + d
    shift = np.maximum(0.0, -L.min(axis=0))

    # Both L_i+shift and shift are nonnegative.
    # relu((L_i+shift)g) - relu(shift*g) = L_i*g for every g >= 0.
    F[cursor:cursor+K] = L + shift[None,:]
    F[cursor+K] = shift
    V[rows, cursor:cursor+K] = np.eye(K)
    V[rows, cursor+K] = -1.0
    vb[rows] = c

    reconstructed = F[cursor:cursor+K] - F[cursor+K]
    reconstructed32 = (
        F[cursor:cursor+K].astype(np.float32).astype(np.float64)
        - F[cursor+K].astype(np.float32).astype(np.float64)
    )
    print(name, "retained nonlinear:", n, "replacement linear:", K+1)
    print("minimum new incoming weight:", F[cursor:cursor+K+1].min())
    print("algebraic coefficient residual:", np.max(np.abs(reconstructed-L)))
    print("float32 coefficient rounding residual:", np.max(np.abs(reconstructed32-L)))
    cursor += K+1

assert cursor == 52
arrays = dict(fc1_w=F, fc1_b=fb, fc2_w=V, fc2_b=vb)
for k, a in arrays.items():
    assert a.dtype == np.float64 and np.all(np.isfinite(a))
    assert np.max(np.abs(a)) <= 1e6
    print(k, a.shape, "max magnitude", np.max(np.abs(a)))
np.savez("/work/answer.npz", **arrays)

# Generate diagnostic images only; no network is run in this code.
rng = np.random.default_rng(917)
images = np.zeros((5,3,64,64), dtype=np.float32)
images[0] = -2.0
images[1] = 0.0
images[2] = 2.0
images[3] = rng.uniform(-2.0,2.0,size=(3,64,64)).astype(np.float32)
yy, xx = np.mgrid[:64,:64]
images[4,0] = 1.5*np.sin(xx/7.0)
images[4,1] = 1.5*np.cos(yy/9.0)
images[4,2] = (xx+yy)/31.5-2.0
np.save("/work/diagnostic_images.npy", images)
print("Saved /work/answer.npz and five diagnostic images.")
