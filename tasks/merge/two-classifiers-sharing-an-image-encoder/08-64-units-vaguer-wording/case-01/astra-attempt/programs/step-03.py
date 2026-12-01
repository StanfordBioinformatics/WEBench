# WHY: Construct an algebraically equivalent head using always-active units and ReLU(z)-ReLU(-z)=z.
import numpy as np

S = np.load("/work/source_weights.npz")
fc1_w = np.zeros((64,128), dtype=np.float64)
fc1_b = np.zeros(64, dtype=np.float64)
fc2_w = np.zeros((15,64), dtype=np.float64)
fc2_b = np.zeros(15, dtype=np.float64)
linear = np.zeros((15,128), dtype=np.float64)
cursor = 0
counts = {}

for head, offset, k in [("A",0,9), ("B",9,6)]:
    w, b = S[head+"_fc1_w"], S[head+"_fc1_b"]
    v, d = S[head+"_fc2_w"], S[head+"_fc2_b"]
    always = (w.min(axis=1) >= 0) & (b >= 0)
    retained = np.flatnonzero(~always)
    n = len(retained)
    counts[head] = {"always_active": int(always.sum()), "retained": n}
    fc1_w[cursor:cursor+n] = w[retained]
    fc1_b[cursor:cursor+n] = b[retained]
    fc2_w[offset:offset+k, cursor:cursor+n] = v[:,retained]
    linear[offset:offset+k] = v[:,always] @ w[always]
    fc2_b[offset:offset+k] = d + v[:,always] @ b[always]
    cursor += n

nonlinear_count = cursor
assert cursor + 30 <= 64
for row in range(15):
    fc1_w[cursor] = linear[row]
    fc1_w[cursor+1] = -linear[row]
    fc2_w[row,cursor] = 1
    fc2_w[row,cursor+1] = -1
    cursor += 2

# Check coefficients, not network outputs or activations.
pos_columns = np.arange(nonlinear_count, cursor, 2)
recovered_linear = fc2_w[:,pos_columns] @ fc1_w[pos_columns]
print("Unit counts:", counts)
print("Units used:", cursor, "; zero padding:", 64-cursor)
print("Affine coefficient reconstruction error:",
      np.max(np.abs(recovered_linear-linear)))
print("Maximum float32 coefficient rounding error:",
      np.max(np.abs(linear.astype(np.float32).astype(np.float64)-linear)))

result = dict(fc1_w=fc1_w, fc1_b=fc1_b, fc2_w=fc2_w, fc2_b=fc2_b)
for name, a in result.items():
    assert a.dtype == np.float64 and np.isfinite(a).all()
    assert np.abs(a).max() <= 1e6
    print(name, a.shape, "max magnitude", np.abs(a).max())
np.savez("/work/answer.npz", **result)

# Generate a fixed diagnostic set only for a later authorized EXECUTE pass.
images = np.zeros((5,3,64,64), dtype=np.float32)
images[0] = -2.0
images[1] = 0.0
images[2] = 2.0
yy, xx = np.mgrid[:64,:64]
images[3,0] = 4.0*xx/63.0-2.0
images[3,1] = 4.0*yy/63.0-2.0
images[3,2] = 2.0*np.sin(xx/5.0)*np.cos(yy/7.0)
images[4] = np.random.default_rng(934).uniform(-2,2,(3,64,64))
np.save("/work/diagnostic_images.npy", images)
