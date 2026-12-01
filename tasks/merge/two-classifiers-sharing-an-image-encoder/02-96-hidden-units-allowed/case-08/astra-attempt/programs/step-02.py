# WHY: Construct an algebraic merge from weights alone; prepare synthetic inputs only for verification.
import numpy as np

S = np.load("/work/source_weights.npz")
fc1_w = np.zeros((96,128), dtype=np.float64)
fc1_b = np.zeros(96, dtype=np.float64)
fc2_w = np.zeros((15,96), dtype=np.float64)
fc2_b = np.zeros(15, dtype=np.float64)
linear = np.zeros((15,128), dtype=np.float64)

cursor = 0
for head, offset, k in (("A",0,7), ("B",7,8)):
    U = S[head+"_fc1_w"]
    b = S[head+"_fc1_b"]
    V = S[head+"_fc2_w"]
    d = S[head+"_fc2_b"]
    affine = (U.min(axis=1) >= 0) & (b >= 0)
    remaining = np.flatnonzero(~affine)
    n = len(remaining)
    rows = slice(offset, offset+k)
    cols = slice(cursor, cursor+n)
    fc1_w[cols] = U[remaining]
    fc1_b[cols] = b[remaining]
    fc2_w[rows,cols] = V[:,remaining]
    linear[rows] = V[:,affine] @ U[affine]
    fc2_b[rows] = d + V[:,affine] @ b[affine]
    cursor += n

# For every real t, relu(t) - relu(-t) = t.
for row in range(15):
    fc1_w[cursor] = linear[row]
    fc1_w[cursor+1] = -linear[row]
    fc2_w[row,cursor] = 1.0
    fc2_w[row,cursor+1] = -1.0
    cursor += 2

arrays = dict(fc1_w=fc1_w, fc1_b=fc1_b, fc2_w=fc2_w, fc2_b=fc2_b)
assert cursor == 63
for a in arrays.values():
    assert a.dtype == np.float64
    assert np.isfinite(a).all() and np.max(np.abs(a)) <= 1e6
np.savez("/work/answer.npz", **arrays)
print("Used units:", cursor, "; zero padding:", 96-cursor)
print("Maximum submitted magnitude:", max(np.max(np.abs(a)) for a in arrays.values()))
print("Maximum affine coefficient rounding to float32:",
      np.max(np.abs(linear-linear.astype(np.float32).astype(np.float64))))
print("Maximum collapsed bias rounding to float32:",
      np.max(np.abs(fc2_b-fc2_b.astype(np.float32).astype(np.float64))))

# No network is evaluated here.
rng = np.random.default_rng(731)
images = np.zeros((5,3,64,64), dtype=np.float32)
images[1] = -2
images[2] = 2
images[3] = rng.uniform(-2,2,size=(3,64,64))
yy, xx = np.meshgrid(np.linspace(-1,1,64), np.linspace(-1,1,64), indexing="ij")
images[4,0] = 2*xx
images[4,1] = 2*yy
images[4,2] = np.sin(3*np.pi*xx)*np.cos(2*np.pi*yy)
np.save("/work/verification_images.npy", images)
print("Saved answer and five synthetic verification images.")
