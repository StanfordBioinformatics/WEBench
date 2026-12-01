# WHY: Construct an algebraically exact merge from weights only, and check
# its weight identities. Synthetic images are prepared solely for EXECUTE.
import numpy as np

S = np.load("/work/source_weights.npz")
F1 = np.zeros((64, 128), dtype=np.float64)
b1 = np.zeros(64, dtype=np.float64)
F2 = np.zeros((15, 64), dtype=np.float64)
b2 = np.zeros(15, dtype=np.float64)
L = np.zeros((15, 128), dtype=np.float64)

cursor = 0
for name, start, k in (("A", 0, 7), ("B", 7, 8)):
    U = S[name+"_fc1_w"]
    b = S[name+"_fc1_b"]
    V = S[name+"_fc2_w"]
    d = S[name+"_fc2_b"]
    linear = (U.min(axis=1) >= 0) & (b >= 0)
    nonlinear = np.flatnonzero(~linear)
    n = len(nonlinear)
    rows = slice(start, start+k)
    units = slice(cursor, cursor+n)
    F1[units] = U[nonlinear]
    b1[units] = b[nonlinear]
    F2[rows, units] = V[:, nonlinear]
    L[rows] = V[:, linear] @ U[linear]
    b2[rows] = d + V[:, linear] @ b[linear]
    assert np.array_equal(F1[units], U[nonlinear])
    assert np.array_equal(F2[rows, units], V[:, nonlinear])
    cursor += n

assert cursor == 36
# For every g >= 0, all of these units are linear:
# (L_i + r)g - rg = L_i g.
r = np.maximum(0.0, -L.min(axis=0))
F1[cursor:cursor+15] = L + r
F1[cursor+15] = r
F2[:, cursor:cursor+15] = np.eye(15)
F2[:, cursor+15] = -1.0

assert np.all(F1[cursor:cursor+16] >= 0)
reconstructed = F2[:, cursor:cursor+16] @ F1[cursor:cursor+16]
print("Nonlinear units:", cursor)
print("Linear representation units:", 16)
print("Total used:", cursor+16)
print("Maximum weight-identity residual:", np.max(np.abs(reconstructed-L)))
print("Linear row norm range:", np.linalg.norm(L, axis=1).min(),
      np.linalg.norm(L, axis=1).max())
print("Offset norm:", np.linalg.norm(r))

answer = dict(fc1_w=F1, fc1_b=b1, fc2_w=F2, fc2_b=b2)
for key, value in answer.items():
    assert value.dtype == np.float64
    assert np.all(np.isfinite(value))
    assert np.max(np.abs(value)) <= 1e6
    print(key, value.shape, "max magnitude", np.max(np.abs(value)))
np.savez("/work/answer.npz", **answer)

# Fixed diagnostic inputs, not used to choose or fit any weights.
rng = np.random.default_rng(2871)
images = np.zeros((5, 3, 64, 64), dtype=np.float64)
y, x = np.mgrid[-1:1:64j, -1:1:64j]
images[1] = np.stack((2*x, 2*y, x+y))
images[2] = rng.uniform(-2, 2, size=(3, 64, 64))
images[3] = np.stack((np.sin(5*x+3*y), np.cos(4*y),
                      np.sin(3*x-4*y))) * 2
checker = ((np.indices((64,64)).sum(axis=0)//4) % 2)*4-2
images[4] = np.stack((checker, -checker, checker))
np.save("/work/diagnostic_images.npy", images)
