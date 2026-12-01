# WHY: Write the analytically derived conversion, verify its coefficient
# identities, and bound sine distortion. No network is run in this block.
import itertools
import numpy as np
import sympy as sp

D = np.load("/work/source_arrays.npz")
q_w = np.array([0., 2., 1., 0.])
t_w, t_b = D["src_W1"][8], D["src_b1"][8]

A1 = np.vstack([np.eye(4), np.zeros((4,4))])
b1 = np.r_[np.zeros(4), np.ones(4)]

# Six triangle outputs:
# |a|/32, |b|/16, |t|/8, triangle((q+1)/4),
# (q+6)/16, (t+8)/16.
A2 = np.vstack([
    D["src_W1"][0]/32,
    D["src_W1"][4]/16,
    t_w/8,
    q_w/4,
    q_w/16,
    t_w/16
])
b2 = np.array([
    D["src_b1"][0]/32, D["src_b1"][4]/16, t_b/8,
    1/4, 6/16, (t_b+8)/16
])

C = np.array([
    [0, 32, -8, 0, -48, 0],
    [32, 0, 0, 0, 64, 0],
    [0, 64, 0, 4, -16, 0],
    [0, 16, 0, 0, 0, -16]
], dtype=np.float64)
d = np.array([44., -32., 48., 5.75])
epsilon = np.ldexp(1., -40)
A3, b3 = epsilon*C, epsilon*d

# The second product layer restores the scale, multiplying by one.
A4 = np.vstack([np.ldexp(np.eye(4),40), np.zeros((4,4))])
b4 = np.r_[np.zeros(4), np.ones(4)]

# Each triple sums to zero. Its third channel is certified slack.
V = np.array([
    [1, 1.5, 0, 0],
    [1, -0.5, 0, 0],
    [-2, -1, 0, 0],
    [0, 0, 1, 2],
    [0, 0, 1, -10],
    [0, 0, -2, 8]
], dtype=np.float64)
c = np.zeros(6)

# Verify the feature identities symbolically, not at any input point.
AA, BB, TT, q, t, tr = sp.symbols("AA BB TT q t tr")
features = sp.Matrix([AA/32, BB/16, TT/8, tr, (q+6)/16, (t+8)/16])
Cs = sp.Matrix(C).applyfunc(lambda x: sp.Rational(float(x)))
ds = sp.Matrix(d).applyfunc(lambda x: sp.Rational(float(x)))
wanted = sp.Matrix([
    26-3*q-TT+2*BB,
    AA+4*q-8,
    42-q+4*tr+4*BB,
    BB-t-sp.Rational(9,4)
])
assert all(sp.expand(e) == 0 for e in Cs*features+ds-wanted)
assert np.array_equal(V[:3].sum(axis=0), np.zeros(4))
assert np.array_equal(V[3:].sum(axis=0), np.zeros(4))

pos, neg = np.maximum(A2,0), np.minimum(A2,0)
lower = pos@D["box_lo"] + neg@D["box_hi"] + b2
upper = pos@D["box_hi"] + neg@D["box_lo"] + b2
print("Certified triangle-preactivation bounds:")
print(np.column_stack([lower,upper]))
assert np.all(lower[[0,1,2]] > -1)
assert np.all(upper[[0,1,2]] < 1)
assert np.all(lower[[4,5]] > 0)
assert np.all(upper[[4,5]] < 1)
assert lower[3] == -1 and upper[3] == 2

M = np.array([62.,45.,93.,14.75])
feature_error = epsilon**2 * M**3 / 6
u_error = (np.abs(V) @ feature_error).reshape(2,3)
head_error = u_error.max(axis=1) + u_error.mean(axis=1)
print("Analytic sine-only absolute output error bounds:", head_error)

answer = dict(A1=A1,b1=b1,A2=A2,b2=b2,A3=A3,b3=b3,
              A4=A4,b4=b4,V=V,c=c)
for name, arr in answer.items():
    assert arr.dtype == np.float64
    assert np.all(np.isfinite(arr)) and np.max(np.abs(arr)) <= 1e15
np.savez("/work/answer.npz", **answer)
print("Wrote /work/answer.npz; largest weight:",
      max(np.max(np.abs(v)) for v in answer.values()))

# Prepare inputs for permitted EXECUTE checks; do not evaluate them here.
corners = np.array(list(itertools.product(*zip(D["box_lo"],D["box_hi"]))), dtype=np.float64)
np.save("/work/corners_a.npy", corners[:8])
np.save("/work/corners_b.npy", corners[8:])
rng = np.random.default_rng(624917)
points = rng.uniform(D["box_lo"], D["box_hi"], size=(8,4))
np.save("/work/interior.npy", points)
