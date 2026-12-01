# WHY: Verify weight-only identities and whole-box bounds, then write the algebraic conversion.
import numpy as np
s = np.load("/work/source_arrays.npz")
W1, d1 = s["src_W1"], s["src_b1"]
W2, d2 = s["src_W2"], s["src_b2"]
Vs, cs = s["src_V"], s["src_c"]
lo, hi = s["box_lo"], s["box_hi"]
R = np.column_stack((W1, d1))
e = np.array([0., 0., 0., 1.])

def affine_bounds(row):
    w, b = row[:3], row[3]
    return np.array([np.maximum(w,0) @ lo + np.minimum(w,0) @ hi + b,
                     np.maximum(w,0) @ hi + np.minimum(w,0) @ lo + b])

ab = np.array([affine_bounds(r) for r in R])
for i,j,m in [(5,1,-.25),(6,3,-1),(8,4,-2),(12,7,-2),(11,10,-4)]:
    assert np.array_equal(R[i], m*R[j])
assert np.array_equal(R[2], .5*R[0]+2*e)
assert ab[9,0] == 4
assert np.array_equal(W2[4], -W2[1]) and d2[4] == -d2[1]
assert np.array_equal(W2[6], -W2[3]) and d2[6] == -d2[3]

# Check the exact second-layer expressions used in the analytic bounds.
expected_W2 = np.zeros((7,13))
expected_W2[0,[4,8,10,11]] = [4,2,4,1]
expected_W2[1,[1,5,7,12]] = [-2,-8,2,1]
expected_W2[2,[3,6,4,8]] = [1.5,.5,-1,-.5]
expected_W2[3,[7,9,10,11,12]] = [2,1,-8,-2,-1]
expected_W2[4] = -expected_W2[1]
expected_W2[5,[0,2,7,9,12]] = [2,-4,-1,-1,.5]
expected_W2[6] = -expected_W2[3]
assert np.array_equal(W2, expected_W2)
assert np.array_equal(d2, [-10,0,14,-26,0,84,26])
assert np.array_equal(Vs, [[2,0,-2,0,0,0,0],
                           [0,.75,-2,0,.25,0,0],
                           [0,0,2,1,0,-.5,0]])
assert np.array_equal(cs, [79,74,88])

M = np.max(np.abs(ab), axis=1)
# p0=4|a4|+4|a10|-10; p1=-2|a1|+2|a7|.
p0_bounds = np.array([-10., 4*M[4]+4*M[10]-10])
p1_bounds = np.array([-2*M[1], 2*M[7]])
# p2=1.5 relu(a3)+.5 relu(-a3)-|a4|+14.
p2_bounds = np.array([14-M[4],
                     14+max(1.5*max(0,ab[3,1]),.5*max(0,-ab[3,0]))])
# p3=2a7+a9-8|a10|-26.
p3_bounds = affine_bounds(2*R[7]+R[9]-26*e) + [-8*M[10],0]
# p5=84-a7-a9+2relu(a0)-2relu(a0+4), last difference in [-8,0].
p5_bounds = affine_bounds(84*e-R[7]-R[9]) + [-8,0]
pb = np.array([p0_bounds,p1_bounds,p2_bounds,p3_bounds,p5_bounds])
assert p2_bounds[0] > 0 and p5_bounds[0] > 0
a_min = np.array([79-2*p2_bounds[1], 74-2*p2_bounds[1],
                  88+2*p2_bounds[0]-.5*p5_bounds[1]])
# Lower bounds for a selected desired branch minus the third head branch.
gaps = np.array([3*a_min[0]+2*p0_bounds[0],
                 3*a_min[1]+1.25*p1_bounds[0],
                 3*a_min[2]+p3_bounds[0]])
assert np.all(gaps > 0)
print("First affine forms, box bounds:\n", ab)
print("Bounds for p[0,1,2,3,5]:\n", pb)
print("Third-head-branch exclusion margins:", gaps)

alpha, beta = 2.**-28, 2.**-30
t = {}
I3 = np.eye(3)
t["A1"] = alpha*np.vstack((I3,-I3))
t["b1"] = np.zeros(6)
t["A2"] = .5*np.block([[I3,-I3],[-I3,I3]])
t["b2"] = np.zeros(6)
t["A3"] = np.zeros((18,6))
t["b3"] = np.zeros(18)
# Triangle operates as absolute value because every argument lies in (-1,1).
t["A3"][:13,:3] = W1/(128*alpha)
t["A3"][:13,3:] = -W1/(128*alpha)
t["b3"][:13] = d1/64
# Three positive triangle channels carry x/8+1/2.
t["A3"][13:16,:3] = I3/(16*alpha)
t["A3"][13:16,3:] = -I3/(16*alpha)
t["b3"][13:16] = .5

# h1 = H*g3 + hd in the exact-linear limit of the sine.
H = np.zeros((13,18))
H[:,:13] = 32*np.eye(13)
H[:,13:16] = 4*W1
hd = .5*d1 - 2*np.sum(W1,axis=1)
sel = np.array([0,1,2,3,5])
P = W2[sel] @ H
pd = W2[sel] @ hd + d2[sel]
t["A4"] = beta*np.vstack((P,-P))
t["b4"] = beta*np.r_[pd,-pd]
I5 = np.eye(5)
pair = .5*np.block([[I5,-I5],[-I5,I5]])
for k in (5,6,7):
    t[f"A{k}"] = pair.copy()
    t[f"b{k}"] = np.zeros(10)

# Each triplet sums to zero; the third branch is excluded by the bounds above.
F = np.array([[0,0,-2,0,0],
              [2,0,-2,0,0],
              [-2,0,4,0,0],
              [0,.75,-2,0,0],
              [0,-.25,-2,0,0],
              [0,-.5,4,0,0],
              [0,0,2,0,-.5],
              [0,0,2,1,-.5],
              [0,0,-4,-1,1]], dtype=np.float64)
t["V"] = np.hstack((F,-F))/(2*beta)
t["c"] = np.array([79,79,-158,74,74,-148,88,88,-176], dtype=np.float64)
assert np.all(F.reshape(3,3,5).sum(axis=1) == 0)
assert np.all(t["c"].reshape(3,3).sum(axis=1) == 0)
for name,a in t.items():
    assert a.dtype == np.float64 and np.all(np.isfinite(a))
    assert np.max(np.abs(a)) <= 1e15
np.savez("/work/answer.npz", **t)
np.savez("/work/design_bounds.npz", first=ab, second=pb, gaps=gaps)

# Analytic sine-error bound, using matrix norms and box radii, not evaluations.
dx = alpha**2 * np.max(np.maximum(np.abs(lo),np.abs(hi)))**3 / 6
dp = (np.abs(W2[sel]) @ np.abs(W1)).sum(axis=1)*dx
pmax = np.max(np.abs(pb),axis=1)+dp
dp += beta**2*pmax**3/6
print("Exact-arithmetic head-branch error bounds:", np.abs(F) @ dp)
print("Largest submitted entry:", max(np.max(np.abs(a)) for a in t.values()))
print("Wrote /work/answer.npz")
