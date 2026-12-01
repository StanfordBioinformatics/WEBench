# WHY: Construct an algebraic, prediction-preserving merge using g >= 0.
# No network outputs or activations are computed here.
import numpy as np
import os
os.makedirs("/work", exist_ok=True)

fw = np.zeros((52, 128), dtype=np.float64)
fb = np.zeros(52, dtype=np.float64)
vw = np.zeros((13, 52), dtype=np.float64)
vb = np.zeros(13, dtype=np.float64)

parts = []
for name, row0, k in [("A", 0, 6), ("B", 6, 7)]:
    U = W[name+"_fc1_w"]
    b = W[name+"_fc1_b"]
    V = W[name+"_fc2_w"]
    c = W[name+"_fc2_b"]
    linear = (U.min(axis=1) >= 0) & (b >= 0)
    nonlinear = ~linear
    parts.append((name, row0, k, U, b, V, c, linear, nonlinear))

cursor = 0
for name, row0, k, U, b, V, c, linear, nonlinear in parts:
    n = int(nonlinear.sum())
    fw[cursor:cursor+n] = U[nonlinear]
    fb[cursor:cursor+n] = b[nonlinear]
    vw[row0:row0+k, cursor:cursor+n] = V[:, nonlinear]
    cursor += n
assert cursor == 39

for name, row0, k, U, b, V, c, linear, nonlinear in parts:
    C = V[:, linear] @ U[linear]
    d = V[:, linear] @ b[linear] + c
    minimum = C.min(axis=0)
    positive_C = C - minimum[None, :]
    assert np.all(positive_C >= 0)

    fw[cursor:cursor+k] = positive_C
    vw[row0:row0+k, cursor:cursor+k] = np.eye(k)
    vb[row0:row0+k] = d

    # Weight-level identity: all pairwise class slopes remain unchanged.
    discrepancy = (positive_C - positive_C[0]) - (C - C[0])
    rounded = positive_C.astype(np.float32).astype(np.float64)
    rounded_discrepancy = (rounded - rounded[0]) - (C - C[0])
    print(name, "linear units:", int(linear.sum()),
          "retained nonlinear:", int(nonlinear.sum()))
    print("pairwise coefficient identity error:", np.max(np.abs(discrepancy)))
    print("float32 pairwise coefficient rounding error:",
          np.max(np.abs(rounded_discrepancy)))
    cursor += k
assert cursor == 52

arrays = dict(fc1_w=fw, fc1_b=fb, fc2_w=vw, fc2_b=vb)
for key, value in arrays.items():
    assert value.dtype == np.float64
    assert np.isfinite(value).all() and np.abs(value).max() <= 1e6
    print(key, value.shape, "maximum magnitude", np.abs(value).max())
np.savez("/work/answer.npz", **arrays)

# Fixed synthetic images for an optional EXECUTE-only numerical sanity check.
rng = np.random.default_rng(2026)
images = np.zeros((4, 3, 64, 64), dtype=np.float32)
images[1] = rng.uniform(-2, 2, size=(3, 64, 64))
yy, xx = np.mgrid[:64, :64]
images[2, 0] = 2*np.sin(xx/7)
images[2, 1] = 2*np.cos(yy/9)
images[2, 2] = 2*np.sin((xx+yy)/11)
images[3, 0] = -2
images[3, 1] = 0.5
images[3, 2] = 2
np.save("/work/sanity_images.npy", images)
print("Saved /work/answer.npz and four synthetic sanity-check images.")
