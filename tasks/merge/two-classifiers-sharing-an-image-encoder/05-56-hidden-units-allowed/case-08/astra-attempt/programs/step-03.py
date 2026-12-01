# WHY: Construct an algebraically exact merge on g >= 0; prepare synthetic verification inputs without running any network.
import numpy as np

fw = np.zeros((56, 128), dtype=np.float64)
fb = np.zeros(56, dtype=np.float64)
vw = np.zeros((15, 56), dtype=np.float64)
vb = np.zeros(15, dtype=np.float64)
cursor = 0
out_start = 0

for name, k in [("A", 7), ("B", 8)]:
    w = np.asarray(W[name+"_fc1_w"], dtype=np.float64)
    b = np.asarray(W[name+"_fc1_b"], dtype=np.float64)
    v = np.asarray(W[name+"_fc2_w"], dtype=np.float64)
    c = np.asarray(W[name+"_fc2_b"], dtype=np.float64)
    linear = (w.min(axis=1) >= 0) & (b >= 0)
    nonlinear = np.flatnonzero(~linear)
    rows = slice(out_start, out_start+k)

    # Preserve every unit not certified always linear.
    n = len(nonlinear)
    fw[cursor:cursor+n] = w[nonlinear]
    fb[cursor:cursor+n] = b[nonlinear]
    vw[rows, cursor:cursor+n] = v[:, nonlinear]
    cursor += n

    # Collapse the certified linear units using weight products.
    L = v[:, linear] @ w[linear]
    vb[rows] = c + v[:, linear] @ b[linear]
    shift = np.maximum(0.0, -L.min(axis=0))
    start = cursor
    fw[start:start+k] = L + shift
    vw[rows, start:start+k] = np.eye(k)
    cursor += k
    fw[cursor] = shift
    vw[rows, cursor] = -1.0
    cursor += 1

    reconstructed = vw[rows, start:cursor] @ fw[start:cursor]
    print(name, "nonlinear units:", n,
          "linear representation units:", k+1,
          "weight-product residual:", np.max(np.abs(reconstructed-L)))
    assert np.min(fw[start:cursor]) >= 0
    out_start += k

answer = dict(fc1_w=fw, fc1_b=fb, fc2_w=vw, fc2_b=vb)
for key, value in answer.items():
    assert value.dtype == np.float64 and np.isfinite(value).all()
    assert np.max(np.abs(value)) <= 1e6
    print(key, value.shape, "maximum magnitude:", np.max(np.abs(value)))
np.savez("/work/answer.npz", **answer)
print("Used units:", cursor, "zero padding:", 56-cursor)

# Fixed procedural probes, solely for checking this already-built construction.
rng = np.random.default_rng(7)
images = np.zeros((5, 3, 64, 64), dtype=np.float64)
images[1] = -2.0
images[2] = 2.0
ramp = np.linspace(-2.0, 2.0, 64)
images[3, 0] = ramp[None, :]
images[3, 1] = ramp[:, None]
images[3, 2] = (ramp[:, None] + ramp[None, :]) / 2
images[4] = rng.uniform(-2.0, 2.0, (3, 64, 64))
np.save("/work/probes.npy", images)
