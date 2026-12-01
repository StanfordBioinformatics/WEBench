# WHY: Construct the analytic conversion from weight identities, and bound its sine approximation error.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)

W1 = np.asarray(W["src_W1"], dtype=np.float64)
sb1 = np.asarray(W["src_b1"], dtype=np.float64)
W2 = np.asarray(W["src_W2"], dtype=np.float64)
sb2 = np.asarray(W["src_b2"], dtype=np.float64)
lo = np.asarray(W["box_lo"], dtype=np.float64)
hi = np.asarray(W["box_hi"], dtype=np.float64)
assert np.array_equal(W["layer_tied"], np.zeros(4))

eps1 = 2.0**-32
eps3 = 2.0**-40
representatives = [0, 3, 4, 5, 6, 7, 9, 12, 14]
pairs = {11: (0, -8.0), 15: (3, -2.0), 10: (5, -1.0),
         8: (6, -0.5), 13: (12, -1.0)}
stable = {1, 2}

tlo = np.maximum(W1, 0) @ lo + np.minimum(W1, 0) @ hi + sb1
thi = np.maximum(W1, 0) @ hi + np.minimum(W1, 0) @ lo + sb1
M = np.maximum(np.abs(tlo), np.abs(thi))
scales = 2.0**np.ceil(np.log2(2*M[representatives]))
assert np.all(M[representatives] / scales <= 0.5)

A1 = np.zeros((10, 5), dtype=np.float64)
b1 = np.zeros(10, dtype=np.float64)
A1[:5] = eps1 * np.eye(5)

A2 = np.zeros((20, 10), dtype=np.float64)
b2 = np.zeros(20, dtype=np.float64)
for k, i in enumerate(representatives):
    A2[k, :5] = W1[i] / (eps1 * scales[k])
    b2[k] = sb1[i] / scales[k]
# The next five triangle channels equal (x_i - lo_i + 1)/16.
A2[9:14, :5] = np.eye(5) / (16*eps1)
b2[9:14] = (1-lo)/16
assert np.all((hi-lo+1)/16 < 0.5)

# Symbolic representation h1 = B*g2 + d, with g2's ideal absolute/affine features.
B = np.zeros((16, 20), dtype=np.float64)
linear = np.zeros((16, 5), dtype=np.float64)
constant = np.zeros(16, dtype=np.float64)
for i in range(16):
    if i in stable:
        assert tlo[i] > 0
        linear[i] = W1[i]
        constant[i] = sb1[i]
    else:
        j, ratio = pairs.get(i, (i, 1.0))
        assert j in representatives
        assert np.array_equal(W1[i], ratio*W1[j])
        assert sb1[i] == ratio*sb1[j]
        k = representatives.index(j)
        B[i, k] = 0.5 * abs(ratio) * scales[k]
        linear[i] = 0.5 * W1[i]
        constant[i] = 0.5 * sb1[i]
B[:, 9:14] = 16*linear
d = constant + linear @ (lo-1)

# Preserve q0, q1, q3, and r=q5/4 through the two final sine layers.
rows = np.array([0, 1, 3, 5])
factors = np.array([1.0, 1.0, 1.0, 0.25])
P = factors[:, None] * (W2 @ B)[rows]
p = factors * (W2 @ d + sb2)[rows]
A3 = np.zeros((8, 20), dtype=np.float64)
b3 = np.zeros(8, dtype=np.float64)
A3[:4] = eps3 * P
b3[:4] = eps3 * p
A4 = np.zeros((8, 8), dtype=np.float64)
b4 = np.zeros(8, dtype=np.float64)
A4[:4, :4] = np.eye(4)

H = np.array([
    [0,  0,  3,  0],
    [0,  0, -3,  0],
    [0,  6, -6,  0],
    [0,  0,  0,  1],
    [0,  0,  0,  0],
    [0,  0,  0, -1],
    [2,  0,  0,  0],
    [-2, 0,  0,  0],
    [0, -3,  0,  0],
], dtype=np.float64)
V = np.zeros((9, 8), dtype=np.float64)
V[:, :4] = H / eps3
c = np.array([0, 0, -798, 0, 0, -96, 0, 0, -3], dtype=np.float64)

answer = dict(A1=A1, b1=b1, A2=A2, b2=b2, A3=A3, b3=b3,
              A4=A4, b4=b4, V=V, c=c)
assert all(a.dtype == np.float64 and np.isfinite(a).all() and
           np.max(np.abs(a)) <= 1e15 for a in answer.values())
np.savez("/work/answer.npz", **answer)

# Domain-wide real-arithmetic error bound using |sin(t)-t| <= |t|^3/6.
hlo, hhi = np.maximum(tlo, 0), np.maximum(thi, 0)
qlo = np.maximum(W2, 0) @ hlo + np.minimum(W2, 0) @ hhi + sb2
qhi = np.maximum(W2, 0) @ hhi + np.minimum(W2, 0) @ hlo + sb2
input_error = eps1**2 * np.maximum(np.abs(lo), np.abs(hi))**3 / 6
q_error = factors * ((np.abs(W2) @ np.abs(W1)) @ input_error)[rows]
q_bound = factors * np.maximum(np.abs(qlo), np.abs(qhi))[rows] + q_error
relay_error = q_error + eps3**2 * q_bound**3 / 3
head_error = 2*np.max((np.abs(H) @ relay_error).reshape(3, 3), axis=1)
print("Absolute-value scales:", scales)
print("Maximum weight magnitude:", max(np.max(np.abs(a)) for a in answer.values()))
print("Certified real-arithmetic sine error bounds:", head_error)
print("This bound does not include float64 roundoff; EXECUTE will check actual evaluations.")
print("Saved /work/answer.npz")

# Generate test inputs only; no network evaluations here.
import itertools
corners = np.array(list(itertools.product(*zip(lo, hi))), dtype=np.float64)
for k in range(4):
    np.save(f"/work/corners_{k}.npy", corners[8*k:8*k+8])
