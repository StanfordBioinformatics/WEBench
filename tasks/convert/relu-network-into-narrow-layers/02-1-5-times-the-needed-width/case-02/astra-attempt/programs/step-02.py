# WHY: Verify symbolic weight identities and box-wide bounds, then write the
# analytically designed conversion. No network is evaluated on any input.
import numpy as np
import sympy as sp

D = np.load("/work/source_arrays.npz")
W1, d1 = D["src_W1"], D["src_b1"]
W2, d2 = D["src_W2"], D["src_b2"]
SV, sc = D["src_V"], D["src_c"]
lo, hi = D["box_lo"], D["box_hi"]

# Affine forms, represented by [x0,x1,x2,x3,constant].
p = np.array([4., -4., -2., 0., 3.])
q = np.array([2., 0., -1., 0., .5])
r = np.array([-2., 0., 1., -1., 1.5])
v = np.array([0., 2., 1., 0., 0.])
one = np.array([0., 0., 0., 0., 1.])
F = np.column_stack((W1, d1))
expected_F = np.stack([
    p, F[1], 30*one-4*v, 4*v-12*one, r, -2*q,
    4*v+4*one, -.5*r, q, -p
])
assert np.array_equal(F, expected_F)

def affine_bounds(f):
    a, b = f[:4], f[4]
    return (np.maximum(a,0)@lo + np.minimum(a,0)@hi + b,
            np.maximum(a,0)@hi + np.minimum(a,0)@lo + b)

bounds = {name: affine_bounds(f) for name,f in
          [("p",p),("q",q),("r",r),("v",v),
           ("first unit 1",F[1]),("first unit 2",F[2])]}
print("Affine interval bounds:", bounds)
assert bounds["first unit 1"][1] == -1
assert bounds["first unit 2"][0] == 2

# Formal basis: 1,p,q,r,v,P,Q,R,U,T, with
# P=|p|, Q=|q|, R=|r|, U=|v+1|, T=|v-3|.
names = ["1","p","q","r","v","P","Q","R","U","T"]
e = np.eye(10)
oneB,pB,qB,rB,vB,PB,QB,RB,UB,TB = e
H = np.stack([
    .5*(PB+pB),
    np.zeros(10),
    30*oneB-4*vB,
    2*vB-6*oneB+2*TB,
    .5*(RB+rB),
    QB-qB,
    2*vB+2*oneB+2*UB,
    .25*(RB-rB),
    .5*(QB+qB),
    .5*(PB-pB)
])
Z = W2 @ H
Z[:,0] += d2
C = 2*oneB + .5*UB - .5*TB  # clip(v+1,0,4)
s = PB+4*vB-8*oneB
t = RB-qB-2.25*oneB
Z_expected = np.stack([
    18.25*oneB-vB-.5*C-.5*QB,
    s,
    -.5*s,
    8*t,
    5.75*oneB-.5*vB+.5*C+RB,
    -.5*PB-.5*qB-4.25*oneB,
    -t
])
assert np.array_equal(Z, Z_expected)

# C is in [0,4]. These conservative bounds prove stable second-layer signs.
z0_lower = 18.25 - 7 - .5*4 - .5*7.5
z4_lower = 5.75 - .5*7
z5_upper = -.5*(-6.5) - 4.25
assert z0_lower > 0 and z4_lower > 0 and z5_upper < 0
print("Second-layer stable-sign bounds:",
      {"z0_lower":z0_lower, "z4_lower":z4_lower, "z5_upper":z5_upper})

# Add formal |s|,|t| basis elements and verify the two output identities.
J = np.zeros((7,12))
J[0,:10] = Z[0]
J[1,:10], J[1,10] = .5*s, .5
J[2,:10], J[2,10] = -.25*s, .25
J[3,:10], J[3,11] = 4*t, 4
J[4,:10] = Z[4]
J[6,:10], J[6,11] = -.5*t, .5
Y = SV @ J
Y[:,0] += sc
B0 = 22*oneB-vB-QB+2*RB+.5*PB
B1 = 50*oneB+4*qB-2*vB+2*C
Y_expected = np.zeros((2,12))
Y_expected[0,:10], Y_expected[0,10] = B0, 1
Y_expected[1,:10], Y_expected[1,11] = B1, 6
assert np.array_equal(Y, Y_expected)
print("Verified: y0 = B0 + |s|; y1 = B1 + 6|t|.")
print("B0 in [7.5,60.5]; B1 in [10,98].")

# Desired logits: (s,-s,-3B0,6t,-6t,-3B1).
L = np.stack([s,-s,-3*B0,6*t,-6*t,-3*B1])

# Product layer 1 is an identity embedding of the four inputs.
A1 = np.zeros((12,4))
A1[:4] = np.eye(4)
b1 = np.zeros(12)
b1[6:] = 1

# Triangle inputs stay inside (-1,1), so triangle equals absolute value.
# Last two used features are strictly positive and therefore pass linearly.
triangle_forms = np.stack([p,q,r,v+one,v-3*one,v+8*one,q+8*one])
A2 = np.zeros((9,6))
b2 = np.zeros(9)
A2[:7,:4] = triangle_forms[:,:4]/64
b2[:7] = triangle_forms[:,4]/64
triangle_bounds = np.array([affine_bounds(f)/np.array([64.,64.])
                            for f in triangle_forms])
assert np.max(np.abs(triangle_bounds)) < 1
assert np.all(triangle_bounds[5:,0] > 0)
print("Triangle input bounds:\n", triangle_bounds)

# Symbolic g2 coefficients in the same formal basis.
G = np.zeros((9,10))
G[:7] = np.stack([PB,QB,RB,UB,TB,vB+8*oneB,qB+8*oneB])/64
M = np.zeros((6,9))
M[:,0] = 64*L[:,5]
M[:,1] = 64*L[:,6]
M[:,2] = 64*L[:,7]
M[:,3] = 64*L[:,8]
M[:,4] = 64*L[:,9]
M[:,5] = 64*L[:,4]
M[:,6] = 64*L[:,2]
d = L[:,0]-8*L[:,4]-8*L[:,2]
reconstructed_L = M @ G
reconstructed_L[:,0] += d
assert np.array_equal(reconstructed_L, L)

eps = 2.**-40
A3, b3 = eps*M, eps*d
A4 = np.zeros((12,6))
A4[:6] = np.eye(6)/eps
b4 = np.zeros(12)
b4[6:] = 1
V, c = np.eye(6), np.zeros(6)
answer = dict(A1=A1,b1=b1,A2=A2,b2=b2,A3=A3,b3=b3,
              A4=A4,b4=b4,V=V,c=c)
assert all(a.dtype == np.float64 and np.isfinite(a).all()
           and np.max(np.abs(a)) <= 1e15 for a in answer.values())
np.savez("/work/answer.npz", **answer)

# Uniform real-arithmetic sine error; floating-point roundoff is separate.
Umax = 294.
print("Uniform sine-induced output error bound:",
      Umax**3 * eps**2 / 3)
print("Largest submitted weight:",
      max(np.max(np.abs(a)) for a in answer.values()))
print("Wrote /work/answer.npz")
