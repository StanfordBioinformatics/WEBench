# WHY: Build an algebraic, weight-only compression and generate diagnostic inputs without running a network.
import os
import numpy as np
os.makedirs("/work", exist_ok=True)

fw = np.zeros((56,128), dtype=np.float64)
fb = np.zeros(56, dtype=np.float64)
ow = np.zeros((18,56), dtype=np.float64)
ob = np.zeros(18, dtype=np.float64)
cursor = 0

for block, X in enumerate(["A","B"]):
    U = np.asarray(W[X+"_fc1_w"], dtype=np.float64)
    b = np.asarray(W[X+"_fc1_b"], dtype=np.float64)
    V = np.asarray(W[X+"_fc2_w"], dtype=np.float64)
    c = np.asarray(W[X+"_fc2_b"], dtype=np.float64)
    linear = (U.min(axis=1) >= 0) & (b >= 0)
    nonlinear = np.flatnonzero(~linear)
    rows = slice(9*block,9*(block+1))

    # Preserve every nonlinear source unit and its outgoing column.
    n = len(nonlinear)
    fw[cursor:cursor+n] = U[nonlinear]
    fb[cursor:cursor+n] = b[nonlinear]
    ow[rows,cursor:cursor+n] = V[:,nonlinear]
    cursor += n

    # Since g >= 0, the other source ReLUs are identities.
    L = V[:,linear] @ U[linear]
    d = c + V[:,linear] @ b[linear]
    shift = np.maximum(0.0, -L.min(axis=0))
    positive_rows = L + shift[None,:]
    assert positive_rows.min() >= 0

    # Nine shifted affine rows, plus one shared offset-cancellation unit.
    fw[cursor:cursor+9] = positive_rows
    ow[rows,cursor:cursor+9] = np.eye(9)
    fw[cursor+9] = shift
    ow[rows,cursor+9] = -1.0
    ob[rows] = d
    cursor += 10

    reconstructed = positive_rows - shift
    reconstructed32 = (positive_rows.astype(np.float32).astype(np.float64)
                       - shift.astype(np.float32).astype(np.float64))
    print(X, "nonlinear units", n,
          "affine reconstruction max error", np.max(np.abs(reconstructed-L)),
          "float32 coefficient rounding error", np.max(np.abs(reconstructed32-L)))

assert cursor == 54
tensors = dict(fc1_w=fw, fc1_b=fb, fc2_w=ow, fc2_b=ob)
for key, value in tensors.items():
    assert value.dtype == np.float64
    assert np.isfinite(value).all() and np.max(np.abs(value)) <= 1e6
    print(key, value.shape, "max magnitude", np.max(np.abs(value)))
np.savez("/work/answer.npz", **tensors)

# Five synthetic diagnostic images; no natural photographs or external data.
rng = np.random.default_rng(817)
images = np.zeros((5,3,64,64), dtype=np.float32)
images[0] = -2.0
images[1] = 0.0
images[2] = 2.0
images[3] = rng.uniform(-2,2,size=(3,64,64)).astype(np.float32)
yy,xx = np.meshgrid(np.linspace(0,2*np.pi,64),np.linspace(0,2*np.pi,64),indexing="ij")
images[4,0] = 1.5*np.sin(xx)
images[4,1] = 1.5*np.cos(yy)
images[4,2] = np.sin(xx+yy)
np.save("/work/sanity.npy", images)
print("Saved /work/answer.npz and /work/sanity.npy; no network evaluated.")
