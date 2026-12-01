# WHY: Construct weights by exact algebraic identities and box interval bounds,
# without evaluating either network at any individual input.
import numpy as np
s = np.load("/work/source_weights.npz")
W1, q1, W2, q2, Vs, cs = [s[k] for k in
    ["src_W1", "src_b1", "src_W2", "src_b2", "src_V", "src_c"]]
lo, hi = s["box_lo"], s["box_hi"]

def affine_bounds(A, b, lower, upper):
    positive, negative = np.maximum(A, 0), np.minimum(A, 0)
    return positive @ lower + negative @ upper + b, positive @ upper + negative @ lower + b

# Layer 1: five distinct absolute preactivations and five shifted coordinates.
representatives = [0, 1, 2, 3, 5]
groups = [0, 1, 2, 3, 0, 4, 4, 3, 2]
scales = np.array([1., 1., 1., 1., -1., 1., -2., -1., -4.])
R, r = W1[representatives], q1[representatives]
assert np.array_equal(W1, scales[:, None] * R[groups])
assert np.array_equal(q1, scales * r[groups])

A1, b1 = np.zeros((12, 5)), np.zeros(12)
A1[:5], b1[:5] = R, r
A1[5:10] = np.eye(5)
b1[5:10] = -lo

# h1 = H g1 + h, identically, from ReLU(sa)=(s*a+abs(s)*abs(a))/2.
H, h = np.zeros((9, 12)), np.zeros(9)
for j, (group, scale) in enumerate(zip(groups, scales)):
    H[j, group] = abs(scale) / 2
    H[j, 5:10] = scale * R[group] / 2
    h[j] = scale * (R[group] @ lo + r[group]) / 2

a_lo, a_hi = affine_bounds(A1, b1, lo, hi)
g1_lo = np.where(a_lo >= 0, a_lo, np.where(a_hi <= 0, -a_hi, 0.))
g1_hi = np.maximum(np.abs(a_lo), np.abs(a_hi))

# Second-layer source preactivations, as affine functions of target g1.
P, q = W2 @ H, W2 @ h + q2
# Source output = (Vs/2)|P g1+q| + B g1+d.
B, d = (Vs @ P) / 2, (Vs @ q) / 2 + cs
linear_lo, linear_hi = affine_bounds(B, d, g1_lo, g1_hi)
shift = np.maximum(0., 1. - np.floor(linear_lo))

A2, b2 = np.zeros((14, 12)), np.zeros(14)
A2[:10], b2[:10] = P, q
A2[10:13], b2[10:13] = B, d + shift
assert np.all(linear_lo + shift >= 1.)
D, e = np.zeros((3, 14)), -shift
D[:, :10] = Vs / 2
D[:, 10:13] = np.eye(3)

# The exact affine readout before the sine is the original source output.
eps = np.ldexp(1., -48)
A3, b3 = np.zeros((6, 14)), np.zeros(6)
A3[:3], b3[:3] = eps * D, eps * e

# Product layer: multiply each used channel by exactly one.
A4, b4 = np.zeros((12, 6)), np.zeros(12)
A4[:3, :3] = np.eye(3)
b4[6:9] = 1.
A5, b5 = np.zeros((6, 6)), np.zeros(6)
A5[:3, :3] = np.eye(3)
V, c = np.zeros((3, 6)), np.zeros(3)
V[:, :3] = np.eye(3) / eps

weights = dict(A1=A1, b1=b1, A2=A2, b2=b2, A3=A3, b3=b3,
               A4=A4, b4=b4, A5=A5, b5=b5, V=V, c=c)
assert all(a.dtype == np.float64 and np.all(np.isfinite(a))
           and np.max(np.abs(a)) <= 1e15 for a in weights.values())
np.savez("/work/answer.npz", **weights)

# Bound the source over the entire box using interval propagation.
s1_lo, s1_hi = affine_bounds(W1, q1, lo, hi)
h1_lo, h1_hi = np.maximum(s1_lo, 0), np.maximum(s1_hi, 0)
s2_lo, s2_hi = affine_bounds(W2, q2, h1_lo, h1_hi)
h2_lo, h2_hi = np.maximum(s2_lo, 0), np.maximum(s2_hi, 0)
y_lo, y_hi = affine_bounds(Vs, cs, h2_lo, h2_hi)
M = np.maximum(np.abs(y_lo), np.abs(y_hi))
# |softsign(sin(eps*y))/eps-y| <= eps*|y|^2 + eps^2*|y|^3/6.
nonlinear_bound = eps * M**2 + eps**2 * M**3 / 6
np.savez("/work/design_bounds.npz", H=H, h=h, D=D, e=e,
         g1_lo=g1_lo, g1_hi=g1_hi, y_lo=y_lo, y_hi=y_hi, eps=eps)
print("Exact sign/scale group identities: verified")
print("First-layer interval bounds:", g1_lo, g1_hi)
print("Affine-channel shifts:", shift)
print("Affine-channel certified minima:", linear_lo + shift)
print("Source output interval lower:", y_lo)
print("Source output interval upper:", y_hi)
print("Ideal conversion absolute-error bounds:", nonlinear_bound)
print("Largest submitted coefficient:", max(np.max(np.abs(a)) for a in weights.values()))
print("Wrote /work/answer.npz")
