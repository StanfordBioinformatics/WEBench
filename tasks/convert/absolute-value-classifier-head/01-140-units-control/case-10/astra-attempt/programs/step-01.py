# WHY: Construct an exact algebraic conversion using weights and box bounds only.
import numpy as np
from pathlib import Path

S = np.asarray(W["src_W"], dtype=np.float64)
b = np.asarray(W["src_b"], dtype=np.float64)
A = np.asarray(W["src_A"], dtype=np.float64)
c = np.asarray(W["src_c"], dtype=np.float64)
lo = np.asarray(W["box_lo"], dtype=np.float64)
hi = np.asarray(W["box_hi"], dtype=np.float64)

L = 0.5 * (A @ S)
k = c + 0.5 * (A @ b)

# Interval lower bounds over the entire supplied box, not network evaluations.
lower = np.sum(np.minimum(L * lo[None, :], L * hi[None, :]), axis=1)
term_bound = np.sum(
    np.maximum(np.abs(L * lo[None, :]), np.abs(L * hi[None, :])),
    axis=1,
)
margin = 1024 * np.finfo(np.float64).eps * (1 + term_bound + np.abs(lower))
shift = -lower + margin

V = np.vstack((S, L))
d = np.concatenate((b, shift))
C = np.concatenate((0.5 * A, np.eye(12, dtype=np.float64)), axis=1)
e = k - shift

arrays = {"V": V, "d": d, "C": C, "e": e}
expected = {"V": (140, 128), "d": (140,), "C": (12, 140), "e": (12,)}
for name, arr in arrays.items():
    assert arr.shape == expected[name]
    assert arr.dtype == np.float64
    assert np.isfinite(arr).all()
    assert np.max(np.abs(arr)) <= 1e12
    print(name, "shape", arr.shape, "max_abs", float(np.max(np.abs(arr))))

Path("/work").mkdir(exist_ok=True)
np.savez("/work/answer.npz", **arrays)
# Copy eight supplied vectors for a diagnostic EXECUTE pass; no evaluation here.
np.save("/work/verify_inputs.npy", np.asarray(W["calibration"][:8], dtype=np.float64))
print("Extra-unit box lower bounds:", lower + shift)
print("Saved /work/answer.npz and eight diagnostic inputs.")
