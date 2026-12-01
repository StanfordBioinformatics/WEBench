# WHY: Construct the target from the verified algebra, bound sine error,
# and prepare test inputs without evaluating either network.
import itertools
import numpy as np
import sympy as sp
from scipy.optimize import linprog

M = np.asarray(W["src_W1"])
v = np.asarray(W["src_b1"])
lo, hi = np.asarray(W["box_lo"]), np.asarray(W["box_hi"])
eps = 2.0**-32

A1 = np.zeros((10,4), dtype=np.float64)
b1 = np.zeros(10, dtype=np.float64)
A1[:4] = np.eye(4)
b1[5:] = 1.0  # Products transmit x; fifth output is zero.

A2 = np.zeros((8,5), dtype=np.float64)
b2 = np.zeros(8, dtype=np.float64)
for row, source_row, scale, shift in [
    (0,8,8,0), (1,4,16,0), (2,0,32,0),
    (3,6,64,0), (4,3,64,0),
    (5,8,16,8), (6,6,128,32)
]:
    A2[row,:4] = M[source_row]/scale
    b2[row] = (v[source_row]+shift)/scale

tri_lo = np.maximum(A2[:,:4],0)@lo + np.minimum(A2[:,:4],0)@hi + b2
tri_hi = np.maximum(A2[:,:4],0)@hi + np.minimum(A2[:,:4],0)@lo + b2
assert np.all(tri_lo[:5] >= -1) and np.all(tri_hi[:5] <= 1)
assert np.all(tri_lo[5:] >= 0) and np.all(tri_hi[5:] <= 1)
print("Triangle preactivation interval bounds:")
print(np.column_stack((tri_lo,tri_hi)))

R = np.array([
    [-8,32,0,0,0,0,-96,0],
    [0,0,32,0,0,0,128,0],
    [0,64,0,16,-16,0,-64,0],
    [0,16,0,0,0,-16,0,0],
    [0,0,0,0,0,0,0,0]
], dtype=np.float64)
r = np.array([53,-44,63,5.75,0], dtype=np.float64)
A3, b3 = eps*R, eps*r

# Symbolically verify the four feature reconstructions.
aa, bb, cc, a, s, U, T = sp.symbols("aa bb cc a s U T")
tri = sp.Matrix([aa/8,bb/16,cc/32,U/64,T/64,
                 (a+8)/16,(s+32)/128,0])
rat = lambda x: sp.Matrix(np.asarray(x).tolist()).applyfunc(sp.Rational)
features = (rat(R)*tri + rat(r)).applyfunc(sp.expand)
d, L = 34-s, (U-T+16)/2
expected = sp.Matrix([
    sp.Rational(3,4)*d-aa+2*bb+sp.Rational(7,2),
    cc-d+22,
    d/2+L/2+4*bb+26,
    bb-a-sp.Rational(9,4), 0
])
assert all(sp.expand(z) == 0 for z in features-expected)
print("Verified reconstructed features:", list(features))

A4 = np.zeros((10,5), dtype=np.float64)
b4 = np.zeros(10, dtype=np.float64)
A4[:5] = np.eye(5)/eps
b4[5:] = 1.0

V = np.array([
    [1,1.5,0,0,0],
    [1,-.5,0,0,0],
    [-2,-1,0,0,0],
    [0,0,1,2,0],
    [0,0,1,-10,0],
    [0,0,-2,8,0]
], dtype=np.float64)
c = np.zeros(6, dtype=np.float64)

params = dict(A1=A1,b1=b1,A2=A2,b2=b2,A3=A3,b3=b3,
              A4=A4,b4=b4,V=V,c=c)
for name, value in params.items():
    assert value.dtype == np.float64
    assert np.all(np.isfinite(value)) and np.max(np.abs(value)) <= 1e15
np.savez("/work/answer.npz", **params)

# A domain-wide analytic sine approximation bound, not sampled behavior.
feature_abs_bounds = np.array([62,45,101,14.75,0.0])
feature_error_bounds = eps**2 * feature_abs_bounds**3 / 6
head_error_bounds = 2*(np.abs(V)@feature_error_bounds).reshape(2,3).max(axis=1)
print("Analytic head-error bounds from sine alone:", head_error_bounds)
print("Largest submitted coefficient:",
      max(np.max(np.abs(value)) for value in params.values()))

corners = np.array(list(itertools.product(*zip(lo,hi))), dtype=np.float64)
np.save("/work/corners_0.npy", corners[:8])
np.save("/work/corners_1.npy", corners[8:])

# LP feasibility witnesses on source kink hyperplanes.
witnesses, labels = [], []
bounds = list(zip(lo,hi))
def witness(label, eq_w, eq_b, sign_w=None, sign_b=None):
    kwargs = {}
    if sign_w is not None:
        kwargs.update(A_ub=np.array([-sign_w]), b_ub=np.array([sign_b]))
    result = linprog(np.zeros(4), A_eq=np.array([eq_w]),
                     b_eq=np.array([-eq_b]), bounds=bounds,
                     method="highs", **kwargs)
    if result.success:
        witnesses.append(result.x)
        labels.append(label)

for label, idx in [("a=0",8),("b=0",4),("c=0",0),("s=0",6),("s=16",3)]:
    witness(label, M[idx], v[idx])
for sign in [-1,1]:
    witness(f"t=0, sign(c)={sign}",
            sign*M[0]-M[2], sign*v[0]-v[2]+22,
            sign*M[0], sign*v[0])
    witness(f"q=0, sign(b)={sign}",
            sign*M[4]-M[8], sign*v[4]-v[8]-2.25,
            sign*M[4], sign*v[4])
print("Prepared LP witnesses:", labels)
witnesses = np.asarray(witnesses, dtype=np.float64)
np.save("/work/kinks_0.npy", witnesses[:8])
rng = np.random.default_rng(20260218)
last = np.vstack((witnesses[8:],
                 rng.uniform(lo,hi,size=(8-len(witnesses[8:]),4))))
np.save("/work/kinks_and_interior.npy", last)
print("Saved /work/answer.npz and four test batches of eight inputs.")
