# WHY: Build an algebraically equivalent merged head from weights alone, and create synthetic inputs solely for an EXECUTE sanity check.
import numpy as np

fc1_w = np.zeros((128, 128), dtype=np.float64)
fc1_b = np.zeros(128, dtype=np.float64)
fc2_w = np.zeros((15, 128), dtype=np.float64)
fc2_b = np.zeros(15, dtype=np.float64)

unit = 0
offset = 0
for X in ["A", "B"]:
    U = np.asarray(W[X+"_fc1_w"], dtype=np.float64)
    b = np.asarray(W[X+"_fc1_b"], dtype=np.float64)
    V = np.asarray(W[X+"_fc2_w"], dtype=np.float64)
    d = np.asarray(W[X+"_fc2_b"], dtype=np.float64)
    K = len(d)
    linear = np.all(U >= 0, axis=1) & (b >= 0)
    nonlinear = np.flatnonzero(~linear)

    for j in nonlinear:
        fc1_w[unit] = U[j]
        fc1_b[unit] = b[j]
        fc2_w[offset:offset+K, unit] = V[:, j]
        unit += 1

    L = V[:, linear] @ U[linear]
    fc2_b[offset:offset+K] = d + V[:, linear] @ b[linear]
    for k in range(K):
        fc1_w[unit] = L[k]
        fc1_w[unit+1] = -L[k]
        fc2_w[offset+k, unit] = 1.0
        fc2_w[offset+k, unit+1] = -1.0
        unit += 2
    offset += K

arrays = dict(fc1_w=fc1_w, fc1_b=fc1_b, fc2_w=fc2_w, fc2_b=fc2_b)
for name, a in arrays.items():
    assert a.dtype == np.float64
    assert np.isfinite(a).all() and np.max(np.abs(a)) <= 1e6
    print(name, a.shape, "max_abs", float(np.max(np.abs(a))))
assert unit <= 128
np.savez("/work/answer.npz", **arrays)
print("Used units:", unit, "; zero padding:", 128-unit)

# Five independently specified synthetic images, not used to choose weights.
rng = np.random.default_rng(104729)
images = np.zeros((5, 3, 64, 64), dtype=np.float32)
images[1] = -2.0
images[2] = 2.0
images[3] = rng.uniform(-2.0, 2.0, size=(3, 64, 64))
yy, xx = np.mgrid[0:64, 0:64]
images[4, 0] = 1.5 * np.sin(xx / 7.0)
images[4, 1] = 1.5 * np.cos(yy / 9.0)
images[4, 2] = 1.5 * np.sin((xx + yy) / 11.0)
np.save("/work/sanity_inputs.npy", images)
print("Saved answer and five synthetic sanity-check images.")
