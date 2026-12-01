# WHY: Write analytically derived modulo-counter weights; no network is run.
import os
import numpy as np

os.makedirs("/work", exist_ok=True)
W = np.zeros((24, 24), dtype=np.float64)
b = np.zeros(24, dtype=np.float64)
V = np.zeros((4, 24), dtype=np.float64)
c = np.array([-1, 3, -3, 0], dtype=np.float64)
h0 = np.zeros(24, dtype=np.float64)

# Each pair (x,f) maintains:
#   0 <= x < M, integer; f = 1 exactly when x = M-1.
# Updates:
#   x' = relu(x + 1 - M*f)
#   f' = relu(x + 3 - M - M*f)
# Initialize so the first maximum occurs at the specified pulse time.
blocks = [
    (0, 24,    11,    0, 5),
    (2, 7056,  6247,  1, 3),
    (4, 49392, 41528, 3, 2),
]
for i, M, first_pulse, output, amplitude in blocks:
    W[i, i] = 1
    W[i, i + 1] = -M
    b[i] = 1
    W[i + 1, i] = 1
    W[i + 1, i + 1] = -M
    b[i + 1] = 3 - M
    h0[i] = M - 1 - first_pulse
    h0[i + 1] = 0
    V[output, i + 1] = amplitude

tensors = dict(W=W, b=b, V=V, c=c, h0=h0)
for a in tensors.values():
    assert a.dtype == np.float64
    assert np.isfinite(a).all()
    assert np.max(np.abs(a)) <= 1e12

np.savez("/work/answer.npz", **tensors)
np.save("/work/start.npy", h0[None, :])
print("Written /work/answer.npz")
print("Initial counter phases:", h0[[0, 2, 4]].astype(int).tolist())
print("Active hidden units: 6; identically zero hidden units: 18.")
