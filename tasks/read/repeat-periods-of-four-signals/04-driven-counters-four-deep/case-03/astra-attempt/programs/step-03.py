# WHY: Apply an exact diagonal coordinate change to expose integer counter equations; no recurrence is evaluated.
import numpy as np
A, b, V, c, h0 = (W[k] for k in ("W","b","V","c","h0"))
s = np.array([
    8, .5, .25, 2, .0625, 1, 4, 4, .25, .5, 4,
    .0625, .03125, .0625, 1, 8, .25, .03125, 16,
    2, .0625, 4, 4
], dtype=np.float64)
An = A * s[None, :] / s[:, None]
bn = b / s
hn = h0 / s
Vn = V * s[None, :]
assert np.array_equal(An, np.rint(An))
assert np.array_equal(bn, np.rint(bn))
assert np.array_equal(hn, np.rint(hn))
for i in range(23):
    terms = [(int(j), int(An[i,j])) for j in np.flatnonzero(An[i])]
    print(f"u{i}: incoming={terms}, bias={int(bn[i])}, initial={int(hn[i])}")
print("Normalized output coefficients:")
print(Vn)
print("Output biases:", c)
np.savez("/work/normalized_analysis.npz", A=An, b=bn, h0=hn, V=Vn, c=c, scales=s)
