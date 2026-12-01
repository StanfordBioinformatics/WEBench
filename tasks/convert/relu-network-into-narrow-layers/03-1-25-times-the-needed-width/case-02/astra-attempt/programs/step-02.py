# WHY: Verify algebraic identities and box-wide bounds, without evaluating a network at any input.
import numpy as np
import sympy as sp

lo, hi = np.asarray(W["box_lo"]), np.asarray(W["box_hi"])
M, v = np.asarray(W["src_W1"]), np.asarray(W["src_b1"])
lower = np.maximum(M, 0) @ lo + np.minimum(M, 0) @ hi + v
upper = np.maximum(M, 0) @ hi + np.minimum(M, 0) @ lo + v
print("First-layer affine bounds:")
print(np.column_stack((lower, upper)))

# a = first affine 8; b = first affine 4; c = first affine 0;
# d = first affine 2; s = 34-d.
assert np.array_equal(M[5], -2*M[8]) and v[5] == -2*v[8]
assert np.array_equal(M[7], -.5*M[4]) and v[7] == -.5*v[4]
assert np.array_equal(M[9], -M[0]) and v[9] == -v[0]
assert np.array_equal(M[3], -M[2]) and v[3]+v[2] == 18
assert np.array_equal(M[6], -M[2]) and v[6]+v[2] == 34
assert upper[1] < 0 and lower[2] > 0

A, B, C, a, b, c, d, L, H = sp.symbols("A B C a b c d L H")
# A=|a|, B=|b|, C=|c|, L=clip(s,0,16), H=relu(s).
h = sp.Matrix([(C+c)/2, 0, d, H-L, (B+b)/2,
               A-a, H, (B-b)/4, (A+a)/2, (C-c)/2])
rational_matrix = lambda arr: sp.Matrix(np.asarray(arr).tolist()).applyfunc(sp.Rational)
p = (rational_matrix(W["src_W2"]) * h +
     rational_matrix(W["src_b2"])).applyfunc(sp.expand)
print("Second-layer preactivations:")
for i, expr in enumerate(p):
    print(i, expr)

t = C-d+22
q = B-a-sp.Rational(9,4)
B0 = sp.Rational(3,4)*d-A+2*B+sp.Rational(7,2)
C1 = d/2+L/2+4*B+26
assert sp.expand(p[1]-t) == 0
assert sp.expand(p[2]+t/2) == 0
assert sp.expand(p[3]-8*q) == 0
assert sp.expand(p[6]+q) == 0
assert sp.expand(2*p[0]+2*p[4]-22-B0) == 0
assert sp.expand(4*p[4]+18-C1) == 0
assert np.array_equal(np.asarray(W["src_V"]),
    np.array([[2,1.5,1,0,2,1,0],[0,0,0,.25,4,-1,10]]))
assert np.array_equal(np.asarray(W["src_c"]), [-22,18])

print("Certified bounds using d in [2,50], A in [0,7.5],")
print("B in [0,10.5], C in [0,25], a in [-6.5,7.5], L in [0,16]:")
print("p0 >=", 2/4-16/8-7.5/2+10.75)
print("p4 >=", 2/8+2)
print("p5 <=", 6.5/2-4.25)
print("Head 0 third-channel slack, t>=0 >=", 65.5-50/4-3*7.5)
print("Head 0 third-channel slack, t<=0 >=", 21.5+1.75*2-3*7.5)
print("Head 1 third-channel slack, q>=0 >=", 3*(30.5+2/2-2*6.5))
print("Head 1 third-channel slack, q<=0 >=", 3*27)
print("Reduced outputs: B0 + max(1.5*t,-0.5*t), C1 + max(2*q,-10*q)")
