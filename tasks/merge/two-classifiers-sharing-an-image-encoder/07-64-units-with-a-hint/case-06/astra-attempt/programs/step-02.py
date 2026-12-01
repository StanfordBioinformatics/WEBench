# WHY: Construct an algebraically exact merged head from weights alone.
# Since g >= 0, all-nonnegative source fc1 units are affine.
# For their combined linear map L, choose s >= 0 with L + s >= 0.
# Then relu((L+s)g) - relu(sg) = Lg.
import numpy as np
import os
os.makedirs("/work", exist_ok=True)

KA, KB, width = 8, 9, 64
F = np.zeros((width, 128), dtype=np.float64)
d = np.zeros(width, dtype=np.float64)
O = np.zeros((KA+KB, width), dtype=np.float64)
c = np.zeros(KA+KB, dtype=np.float64)
L = np.zeros((KA+KB, 128), dtype=np.float64)

cursor = 0
retained = []
for name, start, k in [("A", 0, KA), ("B", KA, KB)]:
    U = W[name+"_fc1_w"]
    b = W[name+"_fc1_b"]
    V = W[name+"_fc2_w"]
    outb = W[name+"_fc2_b"]
    linear = np.all(U >= 0, axis=1) & (b >= 0)
    nonlinear = ~linear
    n = int(nonlinear.sum())
    rows = slice(start, start+k)
    cols = slice(cursor, cursor+n)
    F[cols] = U[nonlinear]
    d[cols] = b[nonlinear]
    O[rows, cols] = V[:, nonlinear]
    L[rows] = V[:, linear] @ U[linear]
    c[rows] = outb + V[:, linear] @ b[linear]
    retained.append((name, n, cursor))
    cursor += n

s = np.maximum(0.0, -L.min(axis=0))
shifted = L + s[None, :]
assert np.all(shifted >= 0) and np.all(s >= 0)
linear_start = cursor
F[cursor:cursor+KA+KB] = shifted
O[:, cursor:cursor+KA+KB] = np.eye(KA+KB)
cursor += KA+KB
F[cursor] = s
O[:, cursor] = -1.0
cursor += 1
assert cursor <= width

# These checks compare weight identities only; they do not evaluate a network.
reconstructed_L = O[:, linear_start:cursor] @ F[linear_start:cursor]
residual = np.max(np.abs(reconstructed_L - L))
np.savez("/work/answer.npz", fc1_w=F, fc1_b=d, fc2_w=O, fc2_b=c)
print("Retained nonlinear units:", retained)
print("Used / zero-padded units:", cursor, width-cursor)
print("Affine weight-identity maximum residual:", float(residual))
print("Effective linear-map range:", float(L.min()), float(L.max()))
print("Largest submitted magnitude:", max(float(np.abs(a).max()) for a in [F,d,O,c]))
print("All arrays finite float64:", all(a.dtype == np.float64 and np.isfinite(a).all() for a in [F,d,O,c]))

# Fixed synthetic images for a subsequent EXECUTE sanity check, not fitting.
images = np.zeros((4, 3, 64, 64), dtype=np.float64)
images[1] = np.linspace(-2.0, 2.0, 64)[None, None, :]
grid = np.indices((64,64)).sum(axis=0)
images[2] = (2.0 * (grid % 2) - 1.0)[None, :, :]
images[3] = np.random.default_rng(2026).uniform(-2.0, 2.0, (3,64,64))
np.save("/work/sanity_inputs.npy", images)
