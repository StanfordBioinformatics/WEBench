# WHY: Use full-box LP analysis to obtain boundary witnesses for EXECUTE,
# and prepare additional inputs without running either network.
import numpy as np
from scipy.optimize import linprog
from itertools import product

S = np.load("/work/source_arrays.npz")
W1, b1 = S["src_W1"], S["src_b1"]
W2, b2 = S["src_W2"], S["src_b2"]
lo, hi = S["box_lo"], S["box_hi"]
reps = np.array([0,2,3,5])
groups = [(0,0,1.), (4,0,-1.), (2,1,1.), (8,1,-4.),
          (3,2,1.), (7,2,-1.), (5,3,1.), (6,3,-2.)]

# Maximize normalized distance from the box faces.
width = hi-lo
box_A = np.vstack([np.column_stack([np.eye(5), width]),
                   np.column_stack([-np.eye(5), width])])
box_b = np.r_[hi, -lo]
objective = np.r_[np.zeros(5), -1.]
bounds = list(zip(lo,hi)) + [(0,0.5)]

def witness(eqA, eqb, regionA=None, regionb=None):
    A, b = box_A, box_b
    if regionA is not None:
        A = np.vstack([A, np.column_stack([regionA, np.zeros(len(regionb))])])
        b = np.r_[b, regionb]
    return linprog(objective, A_ub=A, b_ub=b,
                   A_eq=np.r_[eqA,0.][None,:], b_eq=[eqb],
                   bounds=bounds, method="highs")

points = []
descriptions = []
for row in reps:
    result = witness(W1[row], -b1[row])
    assert result.success
    points.append(result.x[:5])
    descriptions.append(("layer1", int(row), -result.fun))

for row in [1,2,3,6]:
    feasible = []
    for signs in product([-1.,1.], repeat=4):
        signs = np.array(signs)
        active = np.zeros(9)
        active[1] = 1.
        for k,g,factor in groups:
            active[k] = float(factor*signs[g] > 0)
        # Affine coefficients valid throughout this complete activation region.
        Q = W2 @ (active[:,None] * W1)
        q = W2 @ (active*b1) + b2
        regionA = -signs[:,None]*W1[reps]
        regionb = signs*b1[reps]
        result = witness(Q[row], -q[row], regionA, regionb)
        if result.success:
            feasible.append(result)
    assert feasible
    result = min(feasible, key=lambda z:z.fun)
    points.append(result.x[:5])
    descriptions.append(("layer2", row, -result.fun))

points = np.asarray(points, dtype=np.float64)
rng = np.random.default_rng(314159)
nearby = np.clip(points + 1e-9*rng.uniform(-1,1,points.shape), lo, hi)
random_points = rng.uniform(lo,hi,size=(8,5))
np.save("/work/boundaries.npy", points)
np.save("/work/near_boundaries.npy", nearby)
np.save("/work/random_points.npy", random_points)
print("Boundary witnesses (layer, unit, normalized box margin):")
for item in descriptions:
    print(item)
print("Prepared 8 boundary, 8 nearby, and 8 random inputs.")
