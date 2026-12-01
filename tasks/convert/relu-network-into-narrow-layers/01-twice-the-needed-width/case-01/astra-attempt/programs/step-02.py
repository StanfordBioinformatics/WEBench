# WHY: Construct weights algebraically, certify proportional-row identities and
# interval bounds, and normalize the softsign inputs without evaluating a network.
import numpy as np
import json

S = np.load("/work/source_weights.npz")
W1, b1s = S["src_W1"], S["src_b1"]
W2, b2s = S["src_W2"], S["src_b2"]
Vs, cs = S["src_V"], S["src_c"]
lo, hi = S["box_lo"], S["box_hi"]

def affine_bounds(B, d, lower, upper):
    pos, neg = np.maximum(B, 0), np.minimum(B, 0)
    return pos @ lower + neg @ upper + d, pos @ upper + neg @ lower + d

def dyadic_scale(bound, cap):
    bound = np.asarray(bound, dtype=np.float64)
    return np.exp2(-np.ceil(np.log2(np.maximum(bound, 1.0) / cap)))

# Snake(t)-Snake(-t)=2t, an identity for all real t.
A1 = np.vstack([np.eye(3), -np.eye(3)])
b1 = np.zeros(6)
recover_x = 0.5 * np.hstack([np.eye(3), -np.eye(3)])

# Triangle(z)=|z| on [-1,1]. Keep arguments within [-1/4,1/4].
tlo, thi = affine_bounds(W1, b1s, lo, hi)
absmax = np.maximum(np.abs(tlo), np.abs(thi))
absmin = np.where((tlo <= 0) & (thi >= 0), 0,
                  np.minimum(np.abs(tlo), np.abs(thi)))
sabs = dyadic_scale(absmax, 0.25)
sx = dyadic_scale(hi-lo, 0.25)

A2 = np.zeros((16, 6))
b2 = np.zeros(16)
A2[:11] = sabs[:, None] * (W1 @ recover_x)
b2[:11] = sabs * b1s
A2[11:14] = sx[:, None] * recover_x
b2[11:14] = -sx * lo

# h1=H g2+h exactly in real arithmetic.
H = np.zeros((11, 16))
H[:, :11] = np.diag(0.5 / sabs)
H[:, 11:14] = 0.5 * W1 / sx[None, :]
h = 0.5 * (W1 @ lo + b1s)
R = W2 @ H
d = W2 @ h + b2s

# Derive proportional rows of the second preactivation affine map.
extended = np.column_stack([R, d])
refs, groups = [], []
for i in range(14):
    found = False
    for j, ref in enumerate(refs):
        nz = np.flatnonzero(extended[ref])
        if len(nz):
            ratio = extended[i, nz[0]] / extended[ref, nz[0]]
            if np.array_equal(extended[i], ratio * extended[ref]):
                groups[j].append((i, float(ratio)))
                found = True
                break
    if not found:
        refs.append(i)
        groups.append([(i, 1.0)])
assert len(refs) == 10
Cabs = np.column_stack([
    0.5 * sum((abs(ratio) * Vs[:, i] for i, ratio in group), np.zeros(2))
    for group in groups
])

# Interval bounds on layer-2 features, not evaluations at particular inputs.
glo, ghi = np.zeros(16), np.zeros(16)
glo[:11] = sabs * absmin
ghi[:11] = sabs * absmax
ghi[11:14] = sx * (hi-lo)

# y=Cabs*|r_refs| + U*g2+v+cs. Shift the last two terms positive.
U = 0.5 * (Vs @ R)
v = 0.5 * (Vs @ d)
ulo, uhi = affine_bounds(U, v, glo, ghi)
shift = np.maximum(0.0, np.ceil(-ulo)) + 1.0

Q = np.zeros((14, 16))
q = np.zeros(14)
Q[:10] = R[refs]
q[:10] = d[refs]
Q[10:12] = U
q[10:12] = v + shift
qlo, qhi = affine_bounds(Q, q, glo, ghi)
assert np.all(qlo[10:12] >= 1)
scale3 = dyadic_scale(np.maximum(np.abs(qlo), np.abs(qhi)), 1/64)

# Product layer: each channel is its affine expression times the constant 1.
A3 = np.zeros((28, 16))
b3 = np.zeros(28)
A3[:14] = scale3[:, None] * Q
b3[:14] = scale3 * q
b3[14:] = 1.0

# |z4|<=2^-55. In float64, 1+|z4| rounds to 1; in real
# arithmetic its effect is also far below the requested tolerance.
epsilon = 2.0**-49
A4 = epsilon * np.eye(14)
b4 = np.zeros(14)
A5 = (1.0 / epsilon) * np.eye(14)
b5 = np.zeros(14)

V = np.zeros((2, 14))
V[:, :10] = Cabs / scale3[:10][None, :]
V[:, 10:12] = np.eye(2) / scale3[10:12][None, :]
c = cs - shift

answer = dict(A1=A1, b1=b1, A2=A2, b2=b2, A3=A3, b3=b3,
              A4=A4, b4=b4, A5=A5, b5=b5, V=V, c=c)
for name, arr in answer.items():
    assert arr.dtype == np.float64
    assert np.isfinite(arr).all()
    assert np.max(np.abs(arr)) <= 1e15, name
np.savez("/work/answer.npz", **answer)

# Uniform real-arithmetic softsign-error bound after the final head.
norm_bound = scale3 * np.maximum(np.abs(qlo), np.abs(qhi))
softsign_error_bound = np.abs(V) @ (epsilon * norm_bound**2)
print("Proportional-row groups (zero based):", groups)
print("First-layer preactivation intervals:", np.column_stack([tlo, thi]))
print("Correction intervals before shifting:", np.column_stack([ulo, uhi]))
print("Correction shifts:", shift)
print("Product-channel intervals:", np.column_stack([qlo, qhi]))
print("Normalized absolute bounds:", norm_bound)
print("Maximum |softsign input|:", epsilon * np.max(norm_bound))
print("Uniform softsign-only error bounds:", softsign_error_bound)
print("Maximum weight magnitude:", max(np.max(np.abs(a)) for a in answer.values()))
print("Maximum head magnitude:", np.max(np.abs(V)))
print("Saved /work/answer.npz")

np.savez("/work/conversion_certificate.npz",
         H=H, h=h, R=R, d=d, refs=np.array(refs), Cabs=Cabs,
         U=U, v=v, shift=shift, Q=Q, q=q, scale3=scale3,
         glo=glo, ghi=ghi, qlo=qlo, qhi=qhi,
         softsign_error_bound=softsign_error_bound)
