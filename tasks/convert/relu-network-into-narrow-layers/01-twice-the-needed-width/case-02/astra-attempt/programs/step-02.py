# WHY: Verify symbolic identities and box bounds, then construct weights analytically.
# No network is evaluated at any input.
import numpy as np
import sympy as sp

D = np.load("/work/source_arrays.npz")
W1, b1s = D["src_W1"], D["src_b1"]
W2, b2s, Vs, cs = D["src_W2"], D["src_b2"], D["src_V"], D["src_c"]
lo, hi = D["box_lo"], D["box_hi"]

lower = np.maximum(W1, 0) @ lo + np.minimum(W1, 0) @ hi + b1s
upper = np.maximum(W1, 0) @ hi + np.minimum(W1, 0) @ lo + b1s
print("First-layer affine interval bounds:")
print(np.column_stack((lower, upper)))
assert upper[1] < 0 and lower[2] > 0
for i, j, ratio in [(9, 0, -1), (7, 4, -0.5), (8, 5, -0.5)]:
    assert np.array_equal(W1[i], ratio*W1[j])
    assert b1s[i] == ratio*b1s[j]
trow = W1[6].copy()
assert np.array_equal(W1[3], trow) and b1s[3] == -12
assert np.array_equal(W1[2], -trow) and b1s[2] == 30
assert b1s[6] == 4

# Symbols are affine forms and absolute values, not values at sample inputs.
a, d, e, t, pa, pd, pe, pp, pm, absS, absR = sp.symbols(
    "a d e t abs_a abs_d abs_e abs_tplus4 abs_tminus12 abs_S abs_R")
Q = sp.Rational
h = sp.Matrix([
    (pa+a)/2, 0, 30-t, (t-12+pm)/2,
    (pd+d)/2, (pe+e)/2, (t+4+pp)/2,
    (pd-d)/4, (pe-e)/4, (pa-a)/2
])
ratmat = lambda arr: sp.Matrix(np.asarray(arr).tolist()).applyfunc(sp.Rational)
z = (ratmat(W2)*h + ratmat(b2s)).applyfunc(sp.expand)
S = pa+t-8
R = pd+e/2-Q(9,4)
assert sp.expand(z[1]-S) == 0
assert sp.expand(z[2]+S/2) == 0
assert sp.expand(z[3]-8*R) == 0
assert sp.expand(z[6]+R) == 0
assert sp.expand(z[0]-(Q(69,4)-t/4+(pm-pp)/16-pe/4)) == 0
assert sp.expand(z[4]-(Q(27,4)-t/8+(pp-pm)/16+pd)) == 0
assert sp.expand(z[5]-(-pa/2+e/4-Q(17,4))) == 0

# h6-h3 lies in [0,16]. These bounds certify fixed second-layer signs.
stable_bounds = {
    "z2[0] lower": 18.25 - 28/4 - 16/8 - 15/4,
    "z2[4] lower": 5.75 - 28/8,
    "z2[5] upper": 13/4 - 4.25,
}
print("Second-layer sign certificates:", stable_bounds)
assert stable_bounds["z2[0] lower"] > 0
assert stable_bounds["z2[4] lower"] > 0
assert stable_bounds["z2[5] upper"] < 0

h2 = sp.Matrix([
    z[0], (S+absS)/2, (-S+absS)/4,
    4*(R+absR), z[4], 0, (-R+absR)/2
])
ysym = (ratmat(Vs)*h2 + ratmat(cs)).applyfunc(sp.expand)
B0 = 22-t/4-pe/2+2*pd+pa/2
B1 = 54-t/2-2*e+(pp-pm)/4
assert sp.expand(ysym[0]-(B0+absS)) == 0
assert sp.expand(ysym[1]-(B1+6*absR)) == 0
print("Symbolically verified outputs:", list(ysym))
print("Slack lower bounds: B0 >= 7.5; B1 >= 10")

# Layer 1: pass the four inputs through product channels using constant 1.
A1 = np.zeros((16,4), dtype=np.float64)
b1 = np.zeros(16, dtype=np.float64)
A1[:4] = np.eye(4)
b1[8:12] = 1

# Layer 2: seven triangle channels, all on the absolute-value branch.
# They encode |a|, |d|, |e|, |t+4|, |t-12|, t+32, e+16, divided by 64.
A2 = np.zeros((12,8), dtype=np.float64)
b2 = np.zeros(12, dtype=np.float64)
forms = [
    (W1[0], b1s[0]),
    (W1[4], b1s[4]),
    (W1[5], b1s[5]),
    (trow, 4.0),
    (trow, -12.0),
    (trow, 32.0),
    (W1[5], b1s[5]+16.0),
]
for i, (row, bias) in enumerate(forms):
    A2[i,:4] = row/64
    b2[i] = bias/64
    lb = (np.maximum(row,0)@lo + np.minimum(row,0)@hi + bias)/64
    ub = (np.maximum(row,0)@hi + np.minimum(row,0)@lo + bias)/64
    assert -1 < lb <= ub < 1
    if i >= 5:
        assert lb > 0
    print(f"Triangle argument {i} range: [{lb}, {ub}]")

# Layer 3: scaled B0, S, B1, 6R through sine.
eps = 2.0**-30
M = np.zeros((8,12), dtype=np.float64)
q = np.zeros(8, dtype=np.float64)
M[0,[0,1,2,5]] = [32,128,-32,-16]
q[0] = 30
M[1,[0,5]] = [64,64]
q[1] = -40
M[2,[3,4,5,6]] = [16,-16,-32,-128]
q[2] = 102
M[3,[1,6]] = [384,192]
q[3] = -61.5
A3, b3 = eps*M, eps*q

# Layer 4: pass the sine channels through product channels.
A4 = np.zeros((16,8), dtype=np.float64)
b4 = np.zeros(16, dtype=np.float64)
A4[:4,:4] = np.eye(4)
b4[8:12] = 1

# Centered triples make max-minus-mean equal B + |s| for positive B.
V = np.zeros((6,8), dtype=np.float64)
V[0,[0,1]] = [1,1]
V[1,[0,1]] = [1,-1]
V[2,0] = -2
V[3,[2,3]] = [1,1]
V[4,[2,3]] = [1,-1]
V[5,2] = -2
V /= eps
c = np.zeros(6, dtype=np.float64)

out = dict(A1=A1,b1=b1,A2=A2,b2=b2,A3=A3,b3=b3,A4=A4,b4=b4,V=V,c=c)
for name, arr in out.items():
    assert arr.dtype == np.float64 and np.all(np.isfinite(arr))
    assert np.max(np.abs(arr)) <= 1e15
np.savez("/work/answer.npz", **out)
print("Written /work/answer.npz")
print("Analytic sine-error bounds, excluding floating-point rounding:",
      eps**2*(60.5**3+45**3)/6,
      eps**2*(98**3+88.5**3)/6)
print("Largest submitted weight:", max(np.max(np.abs(v)) for v in out.values()))
