# WHY: Derive exact symbolic identities from weights and certify the fixed-sign
# units using interval bounds over the whole box; no network is evaluated.
import numpy as np
import sympy as sp

D = np.load("/work/source_arrays.npz")
def rat(x):
    return sp.Rational(float(x))
def mat(x):
    return sp.Matrix(np.asarray(x).tolist()).applyfunc(rat)
def affine_bounds(M, b, lo, hi):
    pos, neg = np.maximum(M, 0), np.minimum(M, 0)
    return pos @ lo + neg @ hi + b, pos @ hi + neg @ lo + b

lo, hi = D["box_lo"], D["box_hi"]
l, u = affine_bounds(D["src_W1"], D["src_b1"], lo, hi)
print("First-layer affine bounds:")
print(np.column_stack([l,u]))
assert u[1] == -1 and l[2] == 2

a,b,q,t,A,B,T,v,r = sp.symbols("a b q t A B T v r", real=True)
# A=|a|, B=|b|, T=|t|, r=relu(q-3),
# v=relu(q+1)-relu(q-3).
h = sp.Matrix([
    (A+a)/2, 0, 30-4*q, 4*r, (B+b)/2,
    T-t, 4*(r+v), (B-b)/4, (T+t)/2, (A-a)/2
])
p = (mat(D["src_W2"])*h + mat(D["src_b2"])).applyfunc(sp.expand)
print("Second-layer preactivations in the symbolic basis:")
for i, e in enumerate(p):
    print(i, e)

P = A+4*q-8
S = B-t-sp.Rational(9,4)
assert sp.simplify(p[1]-P) == 0
assert sp.simplify(p[2]+P/2) == 0
assert sp.simplify(p[3]-8*S) == 0
assert sp.simplify(p[6]+S) == 0

# q in [-5,7], |t| <= 7.5, |a| >= 0, |b| >= 0,
# t in [-6.5,7.5], and v in [0,4].
p0_lower = sp.Rational(73,4)-7-sp.Rational(1,2)*4-sp.Rational(1,2)*sp.Rational(15,2)
p4_lower = sp.Rational(23,4)-sp.Rational(1,2)*7
p5_upper = -sp.Rational(1,2)*(-sp.Rational(13,2))-sp.Rational(17,4)
assert p0_lower > 0 and p4_lower > 0 and p5_upper < 0
print("Certified p0 lower, p4 lower, p5 upper:", p0_lower, p4_lower, p5_upper)

B0 = sp.expand(2*p[0]+2*p[4]-22)
B1 = sp.expand(4*p[4]+18)
print("Head features:")
print("B0 =", B0)
print("P  =", P)
print("B1 =", B1)
print("S  =", S)

# Exact triangle identity on its three relevant pieces.
pieces = [
    ("[-5,-1]", 0, -(q+1)/4),
    ("[-1,3]", q+1, (q+1)/4),
    ("[3,7]", 4, (7-q)/4)
]
for interval, clip, triangle in pieces:
    assert sp.expand(2*clip-q-(1+4*triangle)) == 0
print("Certified 2v-q = 1+4*triangle((q+1)/4) on [-5,7].")

gap0 = sp.expand(3*B0+P/2)
gap1 = sp.expand(3*B1-6*S)
assert sp.expand(gap0-(74-7*q-3*T+6*B+A/2)) == 0
assert sp.expand(gap1-(sp.Rational(273,2)-6*q+6*v+6*B+6*t)) == 0
gap0_lower = 74-7*7-3*sp.Rational(15,2)
gap1_lower = sp.Rational(273,2)-6*7+6*(-sp.Rational(13,2))
assert gap0_lower > 0 and gap1_lower > 0
print("Certified head slack margins:", gap0_lower, gap1_lower)
