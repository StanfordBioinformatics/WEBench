# WHY: Construct an algebraically exact conversion using weight products and box bounds, without running either network.
import numpy as np

S = np.asarray(W["src_W"], dtype=np.float64)
b = np.asarray(W["src_b"], dtype=np.float64)
A = np.asarray(W["src_A"], dtype=np.float64)
c = np.asarray(W["src_c"], dtype=np.float64)
lo = np.asarray(W["box_lo"], dtype=np.float64)
hi = np.asarray(W["box_hi"], dtype=np.float64)

L = 0.5 * (A @ S)
constant = c + 0.5 * (A @ b)
lower = np.sum(np.where(L >= 0, L * lo, L * hi), axis=1)
bound_scale = np.sum(np.abs(L) * np.maximum(np.abs(lo), np.abs(hi)), axis=1)
margin = np.maximum(1.0, 1e-10 * bound_scale)
shift = np.maximum(0.0, -lower) + margin

V = np.zeros((140, 128), dtype=np.float64)
d = np.zeros(140, dtype=np.float64)
C = np.zeros((12, 140), dtype=np.float64)
V[:128] = S
d[:128] = b
C[:, :128] = 0.5 * A
V[128:] = L
d[128:] = shift
C[:, 128:] = np.eye(12, dtype=np.float64)
e = constant - shift

tensors = dict(V=V, d=d, C=C, e=e)
for name, value in tensors.items():
    assert np.isfinite(value).all()
    assert np.max(np.abs(value)) <= 1e12
np.savez("/work/answer.npz", **tensors)
np.save("/work/verification_inputs.npy",
        np.array(W["calibration"][:8], dtype=np.float64, copy=True))

print("Saved /work/answer.npz")
print("Minimum box lower bound for added units:", float(np.min(lower + shift)))
print("Maximum absolute submitted entry:", max(float(np.max(np.abs(t))) for t in tensors.values()))
print("Added-unit shifts:", shift)
