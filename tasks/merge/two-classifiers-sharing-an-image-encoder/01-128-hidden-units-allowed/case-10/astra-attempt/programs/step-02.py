# WHY: Build an algebraically equivalent merged head using weight products only;
# also prepare synthetic images for an optional EXECUTE-only numerical check.
import numpy as np
S = np.load("/work/source_weights.npz")

fc1_w = np.zeros((128,128), dtype=np.float64)
fc1_b = np.zeros(128, dtype=np.float64)
fc2_w = np.zeros((14,128), dtype=np.float64)
fc2_b = np.zeros(14, dtype=np.float64)
cursor = 0
offset = 0
for name, k in (("A",8), ("B",6)):
    U = S[name+"_fc1_w"]
    b = S[name+"_fc1_b"]
    V = S[name+"_fc2_w"]
    c = S[name+"_fc2_b"]
    linear = (U.min(axis=1) >= 0) & (b >= 0)
    nonlinear = np.flatnonzero(~linear)
    n = len(nonlinear)

    fc1_w[cursor:cursor+n] = U[nonlinear]
    fc1_b[cursor:cursor+n] = b[nonlinear]
    fc2_w[offset:offset+k, cursor:cursor+n] = V[:,nonlinear]
    cursor += n

    M = V[:,linear] @ U[linear]
    fc2_b[offset:offset+k] = c + V[:,linear] @ b[linear]
    start = cursor
    for row in range(k):
        fc1_w[cursor] = M[row]
        fc1_w[cursor+1] = -M[row]
        fc2_w[offset+row,cursor] = 1.0
        fc2_w[offset+row,cursor+1] = -1.0
        cursor += 2

    # Weight-level identity: the positive branch's coefficient reproduces M.
    reconstructed_M = fc2_w[offset:offset+k, start:cursor:2] @ fc1_w[start:cursor:2]
    print(name, "nonlinear units:", n, "paired linear units:", 2*k,
          "linear weight identity residual:", np.max(np.abs(reconstructed_M-M)))
    offset += k

arrays = dict(fc1_w=fc1_w, fc1_b=fc1_b, fc2_w=fc2_w, fc2_b=fc2_b)
for key, a in arrays.items():
    assert a.dtype == np.float64 and np.isfinite(a).all()
    assert np.max(np.abs(a)) <= 1e6
    print(key, a.shape, "max magnitude:", np.max(np.abs(a)))
np.savez("/work/answer.npz", **arrays)
print("Used units:", cursor, "zero-padded units:", 128-cursor)

# These images are generated independently of any network behavior.
rng = np.random.default_rng(901)
images = np.empty((5,3,64,64), dtype=np.float32)
images[0].fill(0)
images[1].fill(-2)
images[2].fill(2)
images[3] = rng.uniform(-2,2,size=(3,64,64))
yy, xx = np.meshgrid(np.linspace(-1,1,64), np.linspace(-1,1,64), indexing="ij")
images[4,0] = 2*xx
images[4,1] = 2*yy
images[4,2] = np.sin(5*xx)*np.cos(5*yy)
np.save("/work/synthetic_check.npy", images)
