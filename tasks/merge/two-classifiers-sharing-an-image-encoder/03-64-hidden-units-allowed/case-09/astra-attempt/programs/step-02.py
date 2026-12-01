# WHY: Algebraically merge the heads on g >= 0, without fitting or running any network.
import numpy as np
from scipy.ndimage import gaussian_filter
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
F = np.zeros((64, 128), dtype=np.float64)
fb = np.zeros(64, dtype=np.float64)
O = np.zeros((18, 64), dtype=np.float64)
ob = np.zeros(18, dtype=np.float64)
cursor = 0

for name, row_start in (("A", 0), ("B", 9)):
    U = np.asarray(W[name+"_fc1_w"], dtype=np.float64)
    b = np.asarray(W[name+"_fc1_b"], dtype=np.float64)
    V = np.asarray(W[name+"_fc2_w"], dtype=np.float64)
    c = np.asarray(W[name+"_fc2_b"], dtype=np.float64)
    linear = np.all(U >= 0, axis=1) & (b >= 0)
    dead = np.all(U <= 0, axis=1) & (b <= 0)
    nonlinear = ~(linear | dead)
    rows = slice(row_start, row_start+9)

    # Preserve every possibly nonlinear unit and its outgoing weights.
    count = int(nonlinear.sum())
    cols = slice(cursor, cursor+count)
    F[cols] = U[nonlinear]
    fb[cols] = b[nonlinear]
    O[rows, cols] = V[:, nonlinear]
    cursor += count

    # Fold all provably linear units, including the output bias.
    L = V[:, linear] @ U[linear]
    d = V[:, linear] @ b[linear] + c

    # These shifts make each new affine unit nonnegative for every g >= 0.
    s = np.maximum(0.0, -L.min(axis=0))
    t = max(0.0, -float(d.min()))
    affine_cols = slice(cursor, cursor+9)
    carrier = cursor+9
    F[affine_cols] = L + s
    fb[affine_cols] = d + t
    F[carrier] = s
    fb[carrier] = t
    O[rows, affine_cols] = np.eye(9)
    O[rows, carrier] = -1.0

    assert np.all(F[cursor:cursor+10] >= 0)
    assert np.all(fb[cursor:cursor+10] >= 0)
    reconstructed_L = O[rows, cursor:cursor+10] @ F[cursor:cursor+10]
    reconstructed_d = O[rows, cursor:cursor+10] @ fb[cursor:cursor+10]
    print(name, "retained nonlinear:", count,
          "weight identity residual:", np.max(np.abs(reconstructed_L-L)),
          "bias identity residual:", np.max(np.abs(reconstructed_d-d)))
    cursor += 10

assert cursor == 54
arrays = dict(fc1_w=F, fc1_b=fb, fc2_w=O, fc2_b=ob)
for key, a in arrays.items():
    assert a.dtype == np.float64 and np.isfinite(a).all()
    assert np.max(np.abs(a)) <= 1e6
    print(key, a.shape, "maximum magnitude", np.max(np.abs(a)))
np.savez("/work/answer.npz", **arrays)
print("Useful units:", cursor, "; zero-padded units:", 64-cursor)

# Fixed synthetic images solely for an EXECUTE wiring/numerical sanity check.
rng = np.random.default_rng(801)
images = np.zeros((5, 3, 64, 64), dtype=np.float64)
yy, xx = np.meshgrid(np.linspace(-1, 1, 64), np.linspace(-1, 1, 64), indexing="ij")
images[1] = np.stack((2*xx, 2*yy, xx+yy))
images[2] = np.stack((np.sin(12*xx), np.cos(9*yy), np.sin(8*(xx+yy)))) * 1.8
images[3] = gaussian_filter(rng.normal(size=(3,64,64)), sigma=(0,2,2))
images[3] *= 1.9 / np.max(np.abs(images[3]))
images[4] = rng.uniform(-2, 2, size=(3,64,64))
np.save("/work/sanity_images.npy", images)
print("Saved answer and five synthetic sanity-check images.")
