# WHY: Construct an algebraically equivalent head using only weight products.
# Since g >= 0, nonnegative incoming rows with nonnegative biases are linear.
# Each collapsed map Lg is encoded as ReLU((L+s)g) - ReLU(sg),
# with s >= 0 and L+s >= 0. No examples are used to choose weights.
import numpy as np
from scipy.ndimage import gaussian_filter

S = np.load("/work/source_weights.npz")
U = np.zeros((52, 128), dtype=np.float64)
b = np.zeros(52, dtype=np.float64)
V = np.zeros((15, 52), dtype=np.float64)
c = np.zeros(15, dtype=np.float64)

cursor = 0
out_start = 0
for name, K in (("A", 9), ("B", 6)):
    oldU = S[name+"_fc1_w"]
    oldb = S[name+"_fc1_b"]
    oldV = S[name+"_fc2_w"]
    oldc = S[name+"_fc2_b"]
    linear = (oldU.min(axis=1) >= 0) & (oldb >= 0)
    nonlinear = ~linear
    count = int(nonlinear.sum())
    rows = slice(out_start, out_start+K)

    # Preserve every nonlinear ridge function and its outgoing weights.
    cols = slice(cursor, cursor+count)
    U[cols] = oldU[nonlinear]
    b[cols] = oldb[nonlinear]
    V[rows, cols] = oldV[:, nonlinear]
    cursor += count

    # Collapse all provably linear units, including their biases.
    L = oldV[:, linear] @ oldU[linear]
    d = oldc + oldV[:, linear] @ oldb[linear]
    shift = np.maximum(0.0, -L.min(axis=0))
    cols = slice(cursor, cursor+K)
    U[cols] = L + shift[None, :]
    V[rows, cols] = np.eye(K)
    cursor += K
    U[cursor] = shift
    V[rows, cursor] = -1.0
    cursor += 1
    c[rows] = d

    # Weight-level certificates; these are not network evaluations.
    affine_cols = slice(cursor-K-1, cursor)
    reconstructed = V[rows, affine_cols] @ U[affine_cols]
    quantized = (V[rows, affine_cols].astype(np.float32).astype(np.float64)
                 @ U[affine_cols].astype(np.float32).astype(np.float64))
    print(name, "nonlinear retained", count, "affine units", K+1)
    print("  collapsed map range:", float(L.min()), float(L.max()))
    print("  nonnegative encoding minimum:", float(U[affine_cols].min()))
    print("  float64 coefficient residual:", float(np.max(np.abs(reconstructed-L))))
    print("  float32-cast coefficient residual:", float(np.max(np.abs(quantized-L))))
    out_start += K

assert cursor == 50
answer = dict(fc1_w=U, fc1_b=b, fc2_w=V, fc2_b=c)
assert all(a.dtype == np.float64 and np.isfinite(a).all()
           and np.abs(a).max() <= 1e6 for a in answer.values())
np.savez("/work/answer.npz", **answer)
print("Used units:", cursor, "; zero padding units:", 52-cursor)
print("Maximum submitted magnitude:", max(float(np.abs(a).max()) for a in answer.values()))

# Fixed synthetic probes for a subsequent EXECUTE-only numerical check.
# They are not training data, and will not be used to fit or modify weights.
rng = np.random.default_rng(202609)
images = np.zeros((5, 3, 64, 64), dtype=np.float32)
images[1] = 2.0
images[2] = rng.uniform(-2, 2, size=(3, 64, 64))
grid = np.linspace(-2, 2, 64, dtype=np.float32)
images[3, 0] = grid[None, :]
images[3, 1] = grid[:, None]
images[3, 2] = 0.5 * (images[3, 0] + images[3, 1])
smooth = gaussian_filter(rng.normal(size=(3,64,64)), sigma=(0,3,3))
smooth *= 1.5 / max(float(np.max(np.abs(smooth))), 1e-12)
images[4] = smooth.astype(np.float32)
np.save("/work/probes.npy", images)
