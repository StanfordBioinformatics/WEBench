# WHY: Construct the exact 140-unit conversion using weight algebra and full-box interval bounds.
import numpy as np

SW = np.asarray(W["src_W"], dtype=np.float64)
sb = np.asarray(W["src_b"], dtype=np.float64)
A = np.asarray(W["src_A"], dtype=np.float64)
c = np.asarray(W["src_c"], dtype=np.float64)
lo = np.asarray(W["box_lo"], dtype=np.float64)
hi = np.asarray(W["box_hi"], dtype=np.float64)

L = (A @ SW) / 2.0
lower = np.sum(np.where(L >= 0.0, L * lo, L * hi), axis=1)
s = 1.0 - lower

V = np.concatenate((SW, L), axis=0)
d = np.concatenate((sb, s))
C = np.concatenate((A / 2.0, np.eye(12, dtype=np.float64)), axis=1)
e = c + (A @ sb) / 2.0 - s

arrays = dict(V=V, d=d, C=C, e=e)
for name, a in arrays.items():
    assert a.dtype == np.float64
    assert np.all(np.isfinite(a))
    assert np.max(np.abs(a)) <= 1e12
    print(name, a.shape, "max_abs", float(np.max(np.abs(a))))

np.savez("/work/answer.npz", **arrays)
print("Minimum interval lower bound for the added units:", float(np.min(lower + s)))
print("Affine coefficient identity residual:",
      float(np.max(np.abs(C[:, 128:] @ V[128:] - L))))
print("Affine constant identity residual:",
      float(np.max(np.abs(C[:, 128:] @ d[128:] + e - (c + (A @ sb) / 2.0)))))

# Copy supplied inputs for an EXECUTE-only numerical check; do not evaluate them here.
np.save("/work/verification_inputs.npy", np.asarray(W["calibration"][:8], dtype=np.float64))
