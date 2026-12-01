# WHY: Construct an algebraically equivalent head on g >= 0 using only weight transformations.
import numpy as np

S = np.load("/work/source_weights.npz")
F = np.zeros((64,128), dtype=np.float64)
b = np.zeros(64, dtype=np.float64)
V = np.zeros((17,64), dtype=np.float64)
d = np.zeros(17, dtype=np.float64)
cursor = 0
row_start = 0

for name, K in (("A",8), ("B",9)):
    U = S[name+"_fc1_w"]
    ub = S[name+"_fc1_b"]
    O = S[name+"_fc2_w"]
    ob = S[name+"_fc2_b"]
    active = np.all(U >= 0, axis=1) & (ub >= 0)
    nonlinear = np.flatnonzero(~active)
    rows = slice(row_start, row_start+K)

    # Retain all units that are not certified always active.
    n = len(nonlinear)
    F[cursor:cursor+n] = U[nonlinear]
    b[cursor:cursor+n] = ub[nonlinear]
    V[rows, cursor:cursor+n] = O[:,nonlinear]
    cursor += n

    # Fold the always-active units into L g + affine_bias.
    L = O[:,active] @ U[active]
    affine_bias = ob + O[:,active] @ ub[active]

    # L + c and c are entrywise nonnegative, so ReLU is the identity
    # for these units on every nonnegative pooled feature vector.
    c = np.maximum(0.0, -np.min(L, axis=0))
    F[cursor:cursor+K] = L + c[None,:]
    V[rows, cursor:cursor+K] = np.eye(K)
    cursor += K
    F[cursor] = c
    V[rows, cursor] = -1.0
    cursor += 1
    d[rows] = affine_bias

    print(name, "nonlinear retained", n,
          "affine coefficient residual", np.max(np.abs((L+c)-c-L)),
          "minimum shifted coefficient", np.min(L+c),
          "affine bias range", (affine_bias.min(), affine_bias.max()))
    row_start += K

arrays = dict(fc1_w=F, fc1_b=b, fc2_w=V, fc2_b=d)
for key, arr in arrays.items():
    assert arr.dtype == np.float64
    assert np.isfinite(arr).all() and np.max(np.abs(arr)) <= 1e6
    print(key, arr.shape, "maximum magnitude", np.max(np.abs(arr)))
np.savez("/work/answer.npz", **arrays)
print("Used units:", cursor, "zero padding:", 64-cursor)

# Fixed synthetic inputs for a sanity check, not for fitting or candidate selection.
rng = np.random.default_rng(202609)
images = np.zeros((5,3,64,64), dtype=np.float64)
images[1] = -2.0
images[2] = 2.0
images[3] = rng.uniform(-2.0, 2.0, size=(3,64,64))
yy, xx = np.mgrid[0:64,0:64]
images[4,0] = 2.0*np.sin(xx/9.0)
images[4,1] = 2.0*np.cos(yy/11.0)
images[4,2] = np.sin((xx+yy)/7.0)
np.save("/work/sanity_inputs.npy", images)
