# WHY: Construct weights algebraically and certify global interval bounds.
# This performs no network evaluation and uses no behavioral fitting.
import numpy as np
S = np.load("/work/source_arrays.npz")
W1, d1 = S["src_W1"], S["src_b1"]
W2, d2 = S["src_W2"], S["src_b2"]
lo, hi = S["box_lo"], S["box_hi"]

def affine_bounds(A, b, l, u):
    return (np.maximum(A,0)@l + np.minimum(A,0)@u + b,
            np.maximum(A,0)@u + np.minimum(A,0)@l + b)

p_lo, p_hi = affine_bounds(W1, d1, lo, hi)
h_lo, h_hi = np.maximum(p_lo,0), np.maximum(p_hi,0)
q_lo, q_hi = affine_bounds(W2, d2, h_lo, h_hi)
print("First preactivation bounds:\n", np.column_stack([p_lo,p_hi]))
print("Second preactivation bounds:\n", np.column_stack([q_lo,q_hi]))
assert q_lo[2] > 0 and q_lo[5] > 0
assert np.array_equal(W2[4], -W2[1]) and d2[4] == -d2[1]
assert np.array_equal(W2[6], -W2[3]) and d2[6] == -d2[3]

# Baselines in the three output formulas.
base_lo = np.array([79-2*q_hi[2], 74-2*q_hi[2],
                    88+2*q_lo[2]-.5*q_hi[5]])
third_margins = np.array([
    3*base_lo[0] + min(0,2*q_lo[0]),
    3*base_lo[1] + min(0,.25*q_lo[1]),
    3*base_lo[2] + min(0,q_lo[3])
])
print("Output baseline lower bounds:", base_lo)
print("Lower bounds on third-logit dominance margins:", third_margins)
assert np.all(base_lo > 0) and np.all(third_margins > 0)

T = {}
shapes = [(6,3),(6,6),(18,6),(10,18),(10,10),
          (20,10),(20,10),(10,10),(10,10),(10,10),(10,10)]
for k, shape in enumerate(shapes,1):
    T[f"A{k}"] = np.zeros(shape, dtype=np.float64)
    T[f"b{k}"] = np.zeros(shape[0], dtype=np.float64)

delta = 2.**-25
sigma = 2.**-6
scale = 2.**-47

# Snake(t)-Snake(-t)=2t, followed by a small-angle sine.
T["A1"][:3] = delta*np.eye(3)
T["A1"][3:] = -delta*np.eye(3)
T["A2"][:3,:3] = .5*np.eye(3)
T["A2"][:3,3:] = -.5*np.eye(3)

# Triangle equals absolute value throughout these argument bounds.
offset = 1-lo
T["A3"][:13,:3] = (sigma/delta)*W1
T["b3"][:13] = sigma*d1
T["A3"][13:16,:3] = (sigma/delta)*np.eye(3)
T["b3"][13:16] = sigma*offset
assert sigma*max(np.max(np.abs(p_lo)),np.max(np.abs(p_hi))) < 1
assert np.all(lo+offset > 0) and np.max(sigma*(hi+offset)) < 1

# ReLU(t)=(|t|+t)/2. Assemble five necessary second preactivations.
selected = np.array([0,1,2,3,5])
R = W2[selected]
T["A4"][:5,:13] = (scale/(2*sigma))*R
T["A4"][:5,13:16] = (scale/(2*sigma))*(R@W1)
T["b4"][:5] = scale*(d2[selected]+.5*R@(d1-W1@offset))

for k in [5,8,9,10,11]:
    T[f"A{k}"] = np.eye(10, dtype=np.float64)
for k in [6,7]:
    T[f"A{k}"][:10] = np.eye(10)
    T[f"b{k}"][10:] = 1.

# Each group sums to zero. Its third member cannot win on the box.
# Columns represent q0,q1,q2,q3,q5.
H = np.array([
    [ 2,   0, -2,  0,   0],
    [ 0,   0, -2,  0,   0],
    [-2,   0,  4,  0,   0],
    [ 0, .75, -2,  0,   0],
    [ 0,-.25, -2,  0,   0],
    [ 0, -.5,  4,  0,   0],
    [ 0,   0,  2,  1, -.5],
    [ 0,   0,  2,  0, -.5],
    [ 0,   0, -4, -1,   1],
], dtype=np.float64)
T["V"] = np.zeros((9,10), dtype=np.float64)
T["V"][:,:5] = H/scale
T["c"] = np.array([79,79,-158,74,74,-148,88,88,-176], dtype=np.float64)

assert all(np.isfinite(a).all() and np.max(np.abs(a)) <= 1e15
           for a in T.values())
np.savez("/work/answer.npz", **T)
np.savez("/work/design_constants.npz", selected=selected, H=H,
         q_lo=q_lo, q_hi=q_hi, base_lo=base_lo, third_margins=third_margins,
         delta=delta, sigma=sigma, scale=scale)
print("Saved /work/answer.npz")
print("Largest weight:", max(np.max(np.abs(a)) for a in T.values()))
B = max(np.max(np.abs(q_lo[selected])),np.max(np.abs(q_hi[selected])))
print("Uniform preactivation magnitude bound:", B)
print("Main small-signal output error bound:",
      2*np.max(np.sum(np.abs(H),axis=1))*2*scale*B**2)
