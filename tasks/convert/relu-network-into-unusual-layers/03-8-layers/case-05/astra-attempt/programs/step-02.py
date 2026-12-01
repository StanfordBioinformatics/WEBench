# WHY: Construct weights analytically from the source and whole-box interval bounds.
# This does not evaluate either network at any input.
import numpy as np
from pathlib import Path

S = np.load("/work/source_arrays.npz")
W1, d1 = S["src_W1"], S["src_b1"]
W2, d2 = S["src_W2"], S["src_b2"]
U, c0 = S["src_V"], S["src_c"]
lo, hi = S["box_lo"], S["box_hi"]

def affine_bounds(M, b, l, h):
    P, N = np.maximum(M, 0), np.minimum(M, 0)
    return P @ l + N @ h + b, P @ h + N @ l + b

t1lo, t1hi = affine_bounds(W1, d1, lo, hi)
h1lo, h1hi = np.maximum(t1lo, 0), np.maximum(t1hi, 0)
t2lo, t2hi = affine_bounds(W2, d2, h1lo, h1hi)
h2lo, h2hi = np.maximum(t2lo, 0), np.maximum(t2hi, 0)
ylo, yhi = affine_bounds(U, c0, h2lo, h2hi)
afflo, affhi = affine_bounds(0.5*U, c0, t2lo, t2hi)

# Power-of-two scales, selected from bounds rather than network evaluations.
eps = 2.0**-60
rho = 2.0**-14
tau = 2.0**-50
shift = np.full(3, 3.0)
t2mag = max(1.0, np.max(np.abs(t2lo)), np.max(np.abs(t2hi)))
s = 2.0**(-int(np.ceil(np.log2(4.0*t2mag))))
offset = np.ceil(np.maximum(0.0, 1.0-afflo))
q = np.exp2(-np.ceil(np.log2(4.0*np.maximum(1.0, affhi+offset))))

# For v = [abs(W1*x+d1); x+shift], h1=B*v+d.
B = np.concatenate([0.5*np.eye(7), 0.5*W1], axis=1)
d = 0.5*(d1-W1@shift)
C = W2@B
e = W2@d+d2
L = 0.5*U@C
ell = 0.5*U@e+c0

T = {}
T["A1"] = np.zeros((26,3))
T["A1"][23:26,:] = eps*np.eye(3)
T["b1"] = np.zeros(26)

# A2 maps block II -> block I on its first use, and block I -> block II
# on its tied second use.
T["A2"] = np.zeros((26,26))
T["A2"][:7,23:26] = (rho/eps)*W1
T["A2"][7:10,23:26] = (rho/eps)*np.eye(3)
T["A2"][10:23,:10] = (s/rho)*C
T["A2"][23:26,:10] = (q[:,None]/rho)*L
T["b2"] = np.zeros(26)
T["b2"][:7] = rho*d1
T["b2"][7:10] = rho*shift

T["b3"] = np.zeros(26)
T["b3"][10:23] = s*e
T["b3"][23:26] = q*(ell+offset)

# Reconstruct y as opposite small signals; the product factors are all 1.
R = np.zeros((3,26))
R[:,10:23] = (0.5/s)*U
R[:,23:26] = np.diag(1.0/q)
T["A4"] = np.zeros((12,26))
T["A4"][:3] = tau*R
T["A4"][3:6] = -tau*R
T["b4"] = np.concatenate([-tau*offset, tau*offset, np.ones(6)])

for k in range(5,9):
    T[f"A{k}"] = np.eye(6)
    T[f"b{k}"] = np.zeros(6)
T["V"] = np.concatenate([np.eye(3),-np.eye(3)], axis=1)/(2.0*tau)
T["c"] = np.zeros(3)

expected = {
    "A1":(26,3),"b1":(26,), "A2":(26,26),"b2":(26,), "b3":(26,),
    "A4":(12,26),"b4":(12,), "A5":(6,6),"b5":(6,),
    "A6":(6,6),"b6":(6,), "A7":(6,6),"b7":(6,),
    "A8":(6,6),"b8":(6,), "V":(3,6),"c":(3,)
}
assert set(T)==set(expected)
for k,shape in expected.items():
    assert T[k].shape==shape and T[k].dtype==np.float64
    assert np.isfinite(T[k]).all() and np.max(np.abs(T[k])) <= 1e15
np.savez("/work/answer.npz", **T)

# Analytic error bounds in exact arithmetic. Floating-point error is separate.
lip = np.abs(U) @ np.abs(W2) @ np.abs(W1)
input_err = eps*np.maximum(np.abs(lo),np.abs(hi))**2
Y = np.maximum(np.abs(ylo),np.abs(yhi))
front_error = lip @ input_err
# The paired tail equals sin(a)*cos(sin(a)^2)/tau,
# a=tau*y/(1+2*tau*abs(y)).
tail_error = 2*tau*Y**2 + tau**2*Y**3/6 + tau**4*Y**5/2
np.savez("/work/design_bounds.npz",
         t1lo=t1lo,t1hi=t1hi,t2lo=t2lo,t2hi=t2hi,
         ylo=ylo,yhi=yhi,afflo=afflo,affhi=affhi,
         eps=eps,rho=rho,tau=tau,s=s,q=q,offset=offset,
         front_error=front_error,tail_error=tail_error)

print("Source output interval bounds:", ylo, yhi)
print("Triangle absolute-channel magnitude bound:", s*t2mag)
print("Triangle affine-channel intervals:", q*(afflo+offset), q*(affhi+offset))
print("Initial-softsign analytic output-error bound:", front_error)
print("Paired-tail analytic output-error bound:", tail_error)
print("Maximum submitted coefficient:", max(np.max(np.abs(a)) for a in T.values()))
print("Wrote /work/answer.npz")
