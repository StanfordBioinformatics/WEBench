# WHY: Derive uniform box bounds, verify algebraic identities, and write weights
# from ReLU(t)=(|t|+t)/2 and a small-angle sine construction. No inputs are run.
import numpy as np
import json

S = np.load("/work/source_arrays.npz")
W1, B1 = S["src_W1"], S["src_b1"]
W2, B2 = S["src_W2"], S["src_b2"]
SV, SC = S["src_V"], S["src_c"]
lo, hi = S["box_lo"], S["box_hi"]

def affine_bounds(M, b, lower, upper):
    pos, neg = np.maximum(M, 0), np.minimum(M, 0)
    return pos @ lower + neg @ upper + b, pos @ upper + neg @ lower + b

a_lo, a_hi = affine_bounds(W1, B1, lo, hi)
h_lo, h_hi = np.maximum(a_lo, 0), np.maximum(a_hi, 0)
t_lo, t_hi = affine_bounds(W2, B2, h_lo, h_hi)
print("First preactivation bounds:\n", np.column_stack((a_lo, a_hi)))
print("Second preactivation bounds:\n", np.column_stack((t_lo, t_hi)))

assert np.array_equal(W2[2], -2*W2[0]) and B2[2] == -2*B2[0]
assert np.array_equal(W2[4], -W2[3]) and B2[4] == -B2[3]
assert t_lo[1] > 0
assert np.array_equal(SV, np.array([
    [0,-2,0,5,1,0], [0,0,0,0,0,.25], [2,1,1,0,0,0]], dtype=np.float64))
assert np.array_equal(SC, np.array([266,32,1], dtype=np.float64))

# Consequently:
# y0 = max(5*t3, -t3) - 2*t1 + 266
# y1 = max(.25*t5, 0) + 32
# y2 = max(2*t0, -2*t0) + t1 + 1.
# Use triples (a,b,-a-b), whose mean is zero.
primary_lower = np.array([266-2*t_hi[1], 32., t_lo[1]+1])
third_upper = np.array([
    -4*t_lo[3]+4*t_hi[1]-532,
    -.25*t_lo[5]-64,
    -2*t_lo[1]-2
])
margins = primary_lower-third_upper
assert np.all(margins > 0)
print("Lower bounds on outputs:", primary_lower)
print("Certified third-logit domination margins:", margins)

indices = np.array([0,1,3,5])
R, d = W2[indices], B2[indices]
L = .5 * R @ W1
q = .5 * R @ B1 + d
ell_lo, ell_hi = affine_bounds(L, q, lo, hi)
shift = np.maximum(0., 1.-ell_lo)
carry_scale = np.exp2(np.ceil(np.log2(2*(ell_hi+shift))))
abs_scale = 128.
assert np.max(np.maximum(np.abs(a_lo), np.abs(a_hi))) < abs_scale
assert np.all(ell_lo+shift > 0)
assert np.all(ell_hi+shift < carry_scale)

epsilon = 2.**-30
A1 = np.zeros((20,5), dtype=np.float64)
b1 = np.zeros(20, dtype=np.float64)
A2 = np.zeros((8,20), dtype=np.float64)
b2 = np.zeros(8, dtype=np.float64)
V = np.zeros((9,8), dtype=np.float64)
c = np.array([266,266,-532,32,32,-64,1,1,-2], dtype=np.float64)

A1[:16], b1[:16] = W1/abs_scale, B1/abs_scale
A1[16:] = L/carry_scale[:,None]
b1[16:] = (q+shift)/carry_scale
A2[:4,:16] = epsilon*.5*abs_scale*R
A2[np.arange(4),16+np.arange(4)] = epsilon*carry_scale
b2[:4] = -epsilon*shift

# Four nonzero sine channels approximate t0, t1, t3, t5 after division by epsilon.
head_coeff = np.array([
    [ 0, -2,  5,    0],
    [ 0, -2, -1,    0],
    [ 0,  4, -4,    0],
    [ 0,  0,  0,  .25],
    [ 0,  0,  0,    0],
    [ 0,  0,  0, -.25],
    [ 2,  1,  0,    0],
    [-2,  1,  0,    0],
    [ 0, -2,  0,    0]], dtype=np.float64)
V[:,:4] = head_coeff/epsilon
assert np.array_equal(head_coeff.reshape(3,3,4).sum(axis=1), np.zeros((3,4)))
assert np.array_equal(c.reshape(3,3).sum(axis=1), np.zeros(3))

M = np.maximum(np.abs(t_lo[indices]), np.abs(t_hi[indices]))
sine_error = epsilon**2 * M**3 / 6
logit_error = np.abs(head_coeff) @ sine_error
output_error = logit_error.reshape(3,3).max(axis=1)
assert np.all(output_error < 1e-10)
assert np.all(2*output_error < margins)
print("Affine carry bounds:\n", np.column_stack((ell_lo,ell_hi)))
print("Carry shifts and scales:", shift, carry_scale)
print("Uniform analytic sine-error bounds per output:", output_error)

tensors = dict(A1=A1,b1=b1,A2=A2,b2=b2,V=V,c=c)
for name, arr in tensors.items():
    assert arr.dtype == np.float64
    assert np.isfinite(arr).all() and np.max(np.abs(arr)) <= 1e15
np.savez("/work/answer.npz", **tensors)
print("Saved /work/answer.npz")
print("Largest weight magnitude:", max(np.max(np.abs(a)) for a in tensors.values()))
with open("/work/construction_bounds.json","w") as f:
    json.dump({
        "second_preactivation_lower":t_lo.tolist(),
        "second_preactivation_upper":t_hi.tolist(),
        "output_lower":primary_lower.tolist(),
        "head_domination_margin":margins.tolist(),
        "analytic_sine_error":output_error.tolist(),
        "epsilon":epsilon
    }, f, indent=2)
