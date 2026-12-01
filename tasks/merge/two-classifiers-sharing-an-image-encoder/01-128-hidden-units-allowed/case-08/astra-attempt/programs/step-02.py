# WHY: Construct an algebraically equivalent merged head using only weight products,
# and prepare synthetic inputs for an independent EXECUTE implementation check.
import numpy as np
import os
os.makedirs("/work", exist_ok=True)

fc1_w = np.zeros((128, 128), dtype=np.float64)
fc1_b = np.zeros(128, dtype=np.float64)
fc2_w = np.zeros((15, 128), dtype=np.float64)
fc2_b = np.zeros(15, dtype=np.float64)

cursor = 0
offset = 0
for name in ("A", "B"):
    U = W[name+"_fc1_w"]
    b = W[name+"_fc1_b"]
    V = W[name+"_fc2_w"]
    c = W[name+"_fc2_b"]
    k = len(c)
    linear = np.all(U >= 0, axis=1) & (b >= 0)
    nonlinear = np.flatnonzero(~linear)
    n = len(nonlinear)

    fc1_w[cursor:cursor+n] = U[nonlinear]
    fc1_b[cursor:cursor+n] = b[nonlinear]
    fc2_w[offset:offset+k, cursor:cursor+n] = V[:, nonlinear]
    cursor += n

    M = V[:, linear] @ U[linear]
    d = c + V[:, linear] @ b[linear]
    fc2_b[offset:offset+k] = d
    for row in range(k):
        fc1_w[cursor] = M[row]
        fc1_w[cursor+1] = -M[row]
        fc2_w[offset+row, cursor] = 1.0
        fc2_w[offset+row, cursor+1] = -1.0
        cursor += 2

    print(name, "retained nonlinear units", n, "signed-pair units", 2*k)
    print("linear coefficient max", float(np.max(np.abs(M))),
          "float32 coefficient rounding max",
          float(np.max(np.abs(M - M.astype(np.float32).astype(np.float64)))))
    offset += k

arrays = dict(fc1_w=fc1_w, fc1_b=fc1_b, fc2_w=fc2_w, fc2_b=fc2_b)
for name, array in arrays.items():
    assert array.dtype == np.float64
    assert np.isfinite(array).all() and np.max(np.abs(array)) <= 1e6
np.savez("/work/answer.npz", **arrays)
print("Used units:", cursor, "; zero-padded units:", 128-cursor)
print("Maximum submitted magnitude:", max(float(np.max(np.abs(a))) for a in arrays.values()))

rng = np.random.default_rng(701)
images = np.zeros((4, 3, 64, 64), dtype=np.float32)
images[1] = 2.0
images[2] = -2.0
images[3] = rng.uniform(-2.0, 2.0, size=(3, 64, 64)).astype(np.float32)
np.save("/work/verification_inputs.npy", images)
