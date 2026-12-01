# WHY: Construct an exact algebraic merge using nonnegative pooled features.
# This operates only on weights; synthetic inputs are saved solely for EXECUTE verification.
import numpy as np

F1 = np.zeros((56,128), dtype=np.float64)
b1 = np.zeros(56, dtype=np.float64)
F2 = np.zeros((14,56), dtype=np.float64)
b2 = np.zeros(14, dtype=np.float64)
cursor = 0
row = 0
metadata = {}

for name, K in [("A",8), ("B",6)]:
    U = W[name+"_fc1_w"]
    b = W[name+"_fc1_b"]
    V = W[name+"_fc2_w"]
    c = W[name+"_fc2_b"]
    linear = np.all(U >= 0, axis=1) & (b >= 0)
    nonlinear = np.flatnonzero(~linear)
    n = len(nonlinear)
    rows = slice(row,row+K)

    # Retain every potentially nonlinear ReLU exactly.
    start = cursor
    F1[cursor:cursor+n] = U[nonlinear]
    b1[cursor:cursor+n] = b[nonlinear]
    F2[rows,cursor:cursor+n] = V[:,nonlinear]
    cursor += n

    # Fold always-active units into C*g + d.
    C = V[:,linear] @ U[linear]
    d = c + V[:,linear] @ b[linear]

    # C+t and t are nonnegative. Their ReLUs are identities on g>=0.
    t = np.maximum(0.0, -C.min(axis=0))
    shifted = C + t[None,:]
    assert np.all(shifted >= 0) and np.all(t >= 0)
    F1[cursor:cursor+K] = shifted
    F2[rows,cursor:cursor+K] = np.eye(K)
    cursor += K
    F1[cursor] = t
    F2[rows,cursor] = -1.0
    cursor += 1
    b2[rows] = d

    error = np.max(np.abs((shifted-t[None,:])-C))
    error32 = np.max(np.abs(
        shifted.astype(np.float32).astype(np.float64)
        - t.astype(np.float32).astype(np.float64)[None,:] - C))
    print(name, "nonlinear units:", n, "affine units:", K+1,
          "coefficient reconstruction error:", error,
          "after float32 coefficient rounding:", error32)
    metadata[name+"_source_indices"] = nonlinear
    metadata[name+"_candidate_indices"] = np.arange(start,start+n)
    row += K

assert cursor == 52
arrays = dict(fc1_w=F1, fc1_b=b1, fc2_w=F2, fc2_b=b2)
for key, value in arrays.items():
    assert value.dtype == np.float64
    assert np.isfinite(value).all() and np.abs(value).max() <= 1e6
    print(key, value.shape, "max abs:", np.abs(value).max())
np.savez("/work/answer.npz", **arrays)
np.savez("/work/merge_metadata.npz", **metadata)

# Fixed synthetic verification images, independent of all network behavior.
rng = np.random.default_rng(913)
images = np.zeros((5,3,64,64), dtype=np.float32)
images[0] = -2.0
images[1] = 2.0
images[2] = 0.0
images[3] = rng.uniform(-2.0,2.0,size=(3,64,64))
coarse = rng.uniform(-2.0,2.0,size=(3,8,8)).astype(np.float32)
images[4] = np.repeat(np.repeat(coarse,8,axis=1),8,axis=2)
np.save("/work/verification_images.npy", images)
print("Saved /work/answer.npz; 52 active slots and 4 unused slots.")
