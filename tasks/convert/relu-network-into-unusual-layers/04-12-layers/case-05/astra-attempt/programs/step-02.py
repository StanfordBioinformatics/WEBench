# WHY: Construct weights algebraically from relu(t)=(|t|+t)/2 and
# certify approximation errors using box-wide bounds, without running a network.
import numpy as np
import json

S = np.load("/work/source_arrays.npz")
W1, d1 = S["src_W1"], S["src_b1"]
W2, d2src = S["src_W2"], S["src_b2"]
Vs, cs = S["src_V"], S["src_c"]
lo, hi = S["box_lo"], S["box_hi"]

def affine_bounds(A, b, l, u):
    Ap, An = np.maximum(A, 0), np.minimum(A, 0)
    return Ap @ l + An @ u + b, Ap @ u + An @ l + b

# Exact lifted representation: h1 = R*g1 + r, with
# g1 = concat(abs(W1*x+d1), x-lo).
p1lo, p1hi = affine_bounds(W1, d1, lo, hi)
g1lo = np.r_[np.maximum(np.maximum(p1lo, -p1hi), 0), np.zeros(3)]
g1hi = np.r_[np.maximum(np.abs(p1lo), np.abs(p1hi)), hi-lo]
R = np.c_[0.5*np.eye(7), 0.5*W1]
r = 0.5*(W1 @ lo + d1)
B = W2 @ R
d = W2 @ r + d2src
C = 0.5*Vs @ B
q = 0.5*Vs @ d + cs

# y = 0.5*Vs*abs(B*g1+d) + C*g1+q.
reslo, reshi = affine_bounds(C, q, g1lo, g1hi)
D = np.ceil(np.maximum(-reslo, 0)) + 1.0
eps1 = 2.0**-48
epsout = 2.0**-48
M4raw = np.r_[np.abs(B) @ g1hi + np.abs(d),
               np.abs(C) @ g1hi + np.abs(q+D)]
scale4 = 2.0**(-int(np.ceil(np.log2(4*np.max(M4raw)))))

shapes = {
    "A1": (10,3), "b1": (10,),
    "A2": (10,10), "b2": (10,),
    "A3": (10,10), "b3": (10,),
    "A4": (16,10), "b4": (16,),
    "A5": (6,16), "b5": (6,),
    "A6": (12,6), "b6": (12,),
    "A7": (12,12), "b7": (12,), "b8": (12,),
    "A9": (6,12), "b9": (6,),
    "A10": (12,6), "b10": (12,),
    "A11": (6,6), "b11": (6,),
    "A12": (6,6), "b12": (6,),
    "V": (3,6), "c": (3,)
}
T = {k: np.zeros(shape, dtype=np.float64) for k,shape in shapes.items()}
T["A1"][:7] = W1
T["b1"][:7] = d1
T["A1"][7:] = np.eye(3)
T["b1"][7:] = -lo
T["A2"][:] = eps1*np.eye(10)
T["A3"][:] = np.eye(10)
T["A4"][:] = (scale4/eps1)*np.vstack([B,C])
T["b4"][:] = scale4*np.r_[d,q+D]
T["A5"][:3,:13] = (epsout/scale4)*0.5*Vs
T["A5"][:3,13:] = (epsout/scale4)*np.eye(3)
T["b5"][:3] = -epsout*D
for name in ["A6", "A7", "A9", "A10", "A11", "A12"]:
    for i in range(3):
        T[name][i,i] = 1.0
T["b10"][6:] = 1.0
T["V"][:,:3] = np.eye(3)/epsout

assert all(a.dtype == np.float64 and np.all(np.isfinite(a))
           and np.max(np.abs(a)) <= 1e15 for a in T.values())
np.savez("/work/answer.npz", **T)

# Bounds on deviations from the intended lifted representation.
# softsign(eps*g1), followed by Snake, differs from eps*g1 by
# at most 2*(eps*g1)^2, since g1 is nonnegative.
lift_error = 2*eps1*g1hi**2
pre2_error = np.abs(B) @ lift_error
res_error = np.abs(C) @ lift_error
pre_tail_error = (0.5*np.abs(Vs) @ np.abs(B) + np.abs(C)) @ lift_error

s2lo, s2hi = affine_bounds(B, d, g1lo, g1hi)
triangle_bound = scale4*np.r_[
    np.maximum(np.abs(s2lo), np.abs(s2hi)) + pre2_error,
    reshi+D+res_error]
res_positive_margin = reslo+D-res_error
assert np.max(triangle_bound) < 0.5
assert np.min(res_positive_margin) > 0

# Source-wide interval bounds (not point evaluations).
h1lo, h1hi = np.maximum(p1lo,0), np.maximum(p1hi,0)
p2lo, p2hi = affine_bounds(W2, d2src, h1lo, h1hi)
h2lo, h2hi = np.maximum(p2lo,0), np.maximum(p2hi,0)
ylo, yhi = affine_bounds(Vs, cs, h2lo, h2hi)
ymag = np.maximum(np.abs(ylo), np.abs(yhi))

# Accumulate analytic tail error from sine, Snake, and softsign.
m = epsout*(ymag+pre_tail_error)
etail = np.zeros(3)
for kind in ["sin", "sin", "snake", "snake", "softsign",
             "product_by_one", "softsign", "sin"]:
    if kind == "sin":
        etail += m**3/6
    elif kind == "snake":
        etail += m**2
        m = m+m**2
    elif kind == "softsign":
        etail += m**2
tail_error = etail/epsout
real_error = pre_tail_error+tail_error

report = {
    "eps1": eps1, "epsout": epsout, "scale4": scale4,
    "offset_D": D.tolist(),
    "triangle_absolute_bound": float(np.max(triangle_bound)),
    "residual_positive_margin": float(np.min(res_positive_margin)),
    "source_output_interval_lo": ylo.tolist(),
    "source_output_interval_hi": yhi.tolist(),
    "pre_tail_error_bound": pre_tail_error.tolist(),
    "tail_error_bound": tail_error.tolist(),
    "real_arithmetic_error_bound": real_error.tolist(),
    "maximum_weight_magnitude": float(max(np.max(np.abs(a)) for a in T.values()))
}
with open("/work/design_report.json","w") as f:
    json.dump(report,f,indent=2)
np.savez("/work/design_bounds.npz", g1hi=g1hi, h1hi=h1hi,
         h2hi=h2hi, real_error=real_error, triangle_bound=triangle_bound)
print(json.dumps(report,indent=2))
print("Saved /work/answer.npz")
