# WHY: Prove algebraic identities and box bounds, then write weights from that design.
# This computes no network activations or outputs at individual inputs.
import numpy as np
S = np.load("/work/source_weights.npz")
W1, d1 = S["src_W1"], S["src_b1"]
W2, d2 = S["src_W2"], S["src_b2"]
lo, hi = S["box_lo"], S["box_hi"]

def affine_bounds(M, b, l, u):
    return (np.maximum(M, 0) @ l + np.minimum(M, 0) @ u + b,
            np.maximum(M, 0) @ u + np.minimum(M, 0) @ l + b)

l1, u1 = affine_bounds(W1, d1, lo, hi)
lh, uh = np.maximum(l1, 0), np.maximum(u1, 0)
l2, u2 = affine_bounds(W2, d2, lh, uh)
assert np.array_equal(W2[2], -2*W2[0]) and d2[2] == -2*d2[0]
assert np.array_equal(W2[4], -W2[3]) and d2[4] == -d2[3]
assert l2[1] > 0
assert np.array_equal(S["src_V"],
    [[0,-2,0,5,1,0], [0,0,0,0,0,.25], [2,1,1,0,0,0]])
assert np.array_equal(S["src_c"], [266,32,1])
print("First-layer affine intervals:\n", np.column_stack([l1,u1]))
print("Second-layer affine interval bounds:\n", np.column_stack([l2,u2]))

# p=(p0,p1,p3,p5). Each p = .5*W2_selected*abs(W1*x+d1) + D*x+d.
selected = np.array([0,1,3,5])
R = W2[selected]
D = .5 * R @ W1
d = .5 * R @ d1 + d2[selected]
ld, ud = affine_bounds(D, d, lo, hi)
print("Affine carrier coefficients:\n", D)
print("Affine carrier biases:", d)
print("Affine carrier bounds:\n", np.column_stack([ld,ud]))

# The head uses two desired branches and their negative sum.
# These sufficient bounds ensure its third branch never wins.
Bmin = 266 - 2*u2[1]
assert Bmin > 0 and Bmin + l2[3] > 0
assert l2[5] > -384
assert l2[1] + 1 > 0
print("Head third-branch certificate quantities:",
      {"Bmin": Bmin, "Bmin+qmin": Bmin+l2[3],
       "smin+384": l2[5]+384, "rmin+1": l2[1]+1})

epsilon = 2.0**-30
delta = 2.0**-36
M1 = np.max(np.maximum(np.abs(l1),np.abs(u1)))
MD = np.max(np.maximum(np.abs(ld),np.abs(ud)))
alpha = 2.0**(-int(np.ceil(np.log2(2*max(1.,M1))))))
beta = 2.0**(-int(np.ceil(np.log2(4*max(1.,MD))))))
print("Scales:", epsilon, delta, alpha, beta)
print("Triangle absolute argument bound:", alpha*M1)
print("Triangle affine-carrier range:", .5+beta*ld, .5+beta*ud)

T = {}
T["A1"] = np.zeros((10,5))
T["A1"][:5] = epsilon*np.eye(5)
T["b1"] = np.zeros(10)

# Product layer: its second factors are exactly one.
T["A2"] = np.zeros((20,10))
T["A2"][:5,:5] = np.eye(5)/epsilon
T["b2"] = np.r_[np.zeros(10),np.ones(10)]

# Triangle agrees with absolute value on [-1,1].
T["A3"] = np.zeros((20,10))
T["A3"][:16,:5] = alpha*W1
T["A3"][16:,:5] = beta*D
T["b3"] = np.r_[alpha*d1, .5+beta*d]

decode = np.column_stack([.5*R/alpha, np.eye(4)/beta])
offset = np.full(4, -.5/beta)
T["A4"] = delta*np.vstack([decode,-decode])
T["b4"] = delta*np.r_[offset,-offset]
T["A5"] = np.eye(8)
T["b5"] = np.zeros(8)
T["A6"] = np.vstack([np.eye(8),np.zeros((8,8))])
T["b6"] = np.r_[np.zeros(8),np.ones(8)]
T["A7"] = np.eye(8)
T["b7"] = np.zeros(8)

# Snake(z)-Snake(-z)=2z, cancelling its even sin^2 term.
contrast = np.column_stack([np.eye(4),-np.eye(4)])/(2*delta)
H = np.array([
    [ 0,-2, 5,   0],
    [ 0,-2,-1,   0],
    [ 0, 4,-4,   0],
    [ 0, 0, 0,   0],
    [ 0, 0, 0, .25],
    [ 0, 0, 0,-.25],
    [ 2, 1, 0,   0],
    [-2, 1, 0,   0],
    [ 0,-2, 0,   0]], dtype=np.float64)
T["V"] = H @ contrast
T["c"] = np.array([266,266,-532,32,32,-64,1,1,-2], dtype=np.float64)
assert np.array_equal(H.reshape(3,3,4).sum(axis=1),np.zeros((3,4)))
assert np.array_equal(T["c"].reshape(3,3).sum(axis=1),np.zeros(3))
for name, a in T.items():
    assert a.dtype == np.float64
    assert np.all(np.isfinite(a)) and np.max(np.abs(a)) <= 1e15

# Real-arithmetic approximation bound, using sine's cubic remainder.
xerr = epsilon**2 * np.maximum(np.abs(lo),np.abs(hi))**3 / 6
perr = np.abs(R) @ np.abs(W1) @ xerr
pbound = np.maximum(np.abs(l2[selected]),np.abs(u2[selected])) + perr
serr = delta**2 * pbound**3 / 3
headerr = (np.abs(H) @ (perr+serr)).reshape(3,3).max(axis=1)
print("Analytic approximation-error bounds, before floating-point roundoff:", headerr)
print("Largest submitted magnitude:", max(np.max(np.abs(a)) for a in T.values()))
np.savez("/work/answer.npz", **T)
np.savez("/work/conversion_bounds.npz", l1=l1, u1=u1, l2=l2, u2=u2,
         selected=selected, H=H, headerr=headerr)
print("Wrote /work/answer.npz")
