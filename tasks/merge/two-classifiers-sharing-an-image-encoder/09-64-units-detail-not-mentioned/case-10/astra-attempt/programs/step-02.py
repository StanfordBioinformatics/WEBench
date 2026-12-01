# WHY: Construct an algebraically equivalent head by folding sign-certified linear units.
import numpy as np
S = np.load("/work/source_weights.npz")
parts = []
for name, offset, K in [("A",0,8), ("B",8,6)]:
    U, b = S[name+"_fc1_w"], S[name+"_fc1_b"]
    V, c = S[name+"_fc2_w"], S[name+"_fc2_b"]
    linear = (U >= 0).all(axis=1) & (b >= 0)
    nonlinear = np.flatnonzero(~linear)
    L = V[:,linear] @ U[linear]
    d = c + V[:,linear] @ b[linear]
    parts.append((name, offset, K, U, b, V, nonlinear, L, d))
    print(name, "certified linear:", int(linear.sum()),
          "retained nonlinear:", len(nonlinear),
          "nonlinear indices:", nonlinear.tolist())
n_nonlinear = sum(len(p[6]) for p in parts)
needed = n_nonlinear + 2*14
assert needed <= 64, needed
F = np.zeros((64,128), dtype=np.float64)
fb = np.zeros(64, dtype=np.float64)
G = np.zeros((14,64), dtype=np.float64)
gb = np.zeros(14, dtype=np.float64)
j = 0
for name, off, K, U, b, V, ids, L, d in parts:
    n = len(ids)
    F[j:j+n] = U[ids]
    fb[j:j+n] = b[ids]
    G[off:off+K,j:j+n] = V[:,ids]
    gb[off:off+K] = d
    j += n
for name, off, K, U, b, V, ids, L, d in parts:
    start = j
    for r in range(K):
        F[j] = L[r]
        F[j+1] = -L[r]
        G[off+r,j] = 1
        G[off+r,j+1] = -1
        j += 2
    # This checks coefficient identities, not network behavior on inputs.
    reconstructed = G[off:off+K,start:j:2] @ F[start:j:2]
    print(name, "affine coefficient reconstruction error:",
          float(np.max(np.abs(reconstructed-L))))
assert j == needed
arrays = dict(fc1_w=F, fc1_b=fb, fc2_w=G, fc2_b=gb)
assert all(x.dtype == np.float64 and np.isfinite(x).all()
           and np.max(np.abs(x)) <= 1e6 for x in arrays.values())
np.savez("/work/answer.npz", **arrays)
print("Total units:", j, "of 64")
for key, val in arrays.items():
    print(key, val.shape, "maximum magnitude:", float(np.max(np.abs(val))))
# Prepare fixed synthetic test images only for EXECUTE; no network is evaluated here.
rng = np.random.default_rng(2026)
images = np.zeros((4,3,64,64), dtype=np.float32)
images[1] = -2.0
images[2] = 2.0
images[3] = rng.uniform(-2.0,2.0,size=(3,64,64)).astype(np.float32)
np.save("/work/synthetic_checks.npy", images)
