# WHY: Construct weights algebraically and bound approximation error over the box;
# no network is evaluated at any input.
import numpy as np
S = np.load("/work/source_arrays.npz")
W1, d1 = S["src_W1"], S["src_b1"]
W2, d2 = S["src_W2"], S["src_b2"]
U, c0 = S["src_V"], S["src_c"]
lo, hi = S["box_lo"], S["box_hi"]
s = 2.0**-48

# Exact interval bounds on first-layer affine forms.
lower1 = np.maximum(W1, 0) @ lo + np.minimum(W1, 0) @ hi + d1
upper1 = np.maximum(W1, 0) @ hi + np.minimum(W1, 0) @ lo + d1
hmax = np.maximum(upper1, 0)
assert lower1[1] > 0

# Algebraic h1 = H [four absolute forms, x-lo, three zeros] + d.
canonical = [0, 2, 3, 5]
groups = [(0, 0, 1.), (4, 0, -1.),
          (2, 1, 1.), (8, 1, -4.),
          (3, 2, 1.), (7, 2, -1.),
          (5, 3, 1.), (6, 3, -2.)]
H = np.zeros((9, 12))
d = np.zeros(9)
for i, j, a in groups:
    k = canonical[j]
    assert np.array_equal(W1[i], a * W1[k])
    assert d1[i] == a * d1[k]
    H[i, j] = abs(a) / 2
    H[i, 4:9] = W1[i] / 2
    d[i] = d1[i] / 2 + H[i, 4:9] @ lo  # coordinate-change constant
H[1, 4:9] = W1[1]
d[1] = d1[1] + H[1, 4:9] @ lo

P = {}
shapes = [(20, 5), (12, 10), (10, 12), (10, 10),
          (10, 10), (10, 10), (10, 10), (14, 10),
          (6, 14), (6, 6), (6, 6), (6, 6)]
for k, shape in enumerate(shapes, 1):
    P[f"A{k}"] = np.zeros(shape, dtype=np.float64)
    P[f"b{k}"] = np.zeros(shape[0], dtype=np.float64)

# Product layer passes x through by multiplying it by one.
P["A1"][:5, :] = np.eye(5)
P["b1"][10:] = 1
P["A2"][:4, :5] = W1[canonical]
P["b2"][:4] = d1[canonical]
P["A2"][4:9, :5] = np.eye(5)
P["b2"][4:9] = -lo

P["A3"][:9, :] = s * H
P["b3"][:9] = s * d
for k in range(4, 8):
    P[f"A{k}"][:] = np.eye(10)

# ReLU(t) = (|t| + t)/2. Three shifted-positive channels carry U t / 2.
R = 0.5 * U @ W2
r0 = 0.5 * U @ d2
rlo = r0 + np.minimum(R, 0) @ hmax
M = np.maximum(1., 1. - rlo)
P["A8"][:10, :9] = W2
P["b8"][:10] = s * d2
P["A8"][10:13, :9] = R
P["b8"][10:13] = s * (r0 + M)

P["A9"][:3, :10] = 0.5 * U
P["A9"][:3, 10:13] = np.eye(3)
P["b9"][:3] = -s * M
for k in range(10, 13):
    P[f"A{k}"][:] = np.eye(6)
P["V"] = np.zeros((3, 6), dtype=np.float64)
P["V"][:, :3] = np.eye(3) / s
P["c"] = c0.copy()

# Uniform real-arithmetic approximation bound:
# |Snake(t)-t| <= t^2; |sin(t)-t| <= |t|^3/6.
a = s * hmax
e3 = a*a
a3 = a + e3
e4 = e3 + a3*a3
a4 = a + e4
e7 = e4 + 0.5 * a4**3
residual_perturbation = np.abs(R) @ e7
assert np.all(s * (rlo + M) > residual_perturbation)

h2max = np.maximum(np.maximum(W2, 0) @ hmax + d2, 0)
qmax = np.abs(U) @ h2max
epre9 = (0.5 * np.abs(U) @ np.abs(W2) + np.abs(R)) @ e7
a9 = s * qmax + epre9
a_after9 = a9 + a9*a9
err = (epre9 + a9*a9 + a_after9**3 / 3 + a_after9*a_after9) / s

assert set(P) == {f"{t}{k}" for k in range(1, 13) for t in ["A", "b"]} | {"V", "c"}
assert all(v.dtype == np.float64 and np.all(np.isfinite(v))
           and np.max(np.abs(v)) <= 1e15 for v in P.values())
np.savez("/work/answer.npz", **P)
np.savez("/work/design_bounds.npz", scale=s, hmax=hmax, shifts=M,
         real_arithmetic_error=err, output_magnitude_bound=qmax + np.abs(c0))
print("First-layer affine intervals:", np.stack([lower1, upper1], axis=1))
print("Positive residual-channel shifts:", M)
print("Uniform real-arithmetic absolute-error bounds:", err)
print("Maximum submitted weight:", max(np.max(np.abs(v)) for v in P.values()))
print("Wrote /work/answer.npz")
