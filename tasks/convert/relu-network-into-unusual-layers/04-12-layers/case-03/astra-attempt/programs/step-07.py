# WHY: Generate test inputs from the box and affine-region LPs only.
# LP boundary witnesses are permitted domain analysis; no network is evaluated.
import itertools
import numpy as np
from scipy.optimize import linprog

S = np.load("/work/source_arrays.npz")
W1, b1 = S["src_W1"], S["src_b1"]
W2, b2 = S["src_W2"], S["src_b2"]
lo, hi = S["box_lo"], S["box_hi"]
width = hi - lo
rng = np.random.default_rng(20260320)
np.save("/work/random_inputs.npy", rng.uniform(lo, hi, size=(8, 5)))

# Maximize distance from box faces, subject to an affine zero constraint.
obj = np.r_[np.zeros(5), -1.]
boxA = np.vstack([np.c_[np.eye(5), width], np.c_[-np.eye(5), width]])
boxb = np.r_[hi, -lo]
bounds = list(zip(lo, hi)) + [(0., 0.5)]

def boundary_lp(q, r, extraA=None, extrab=None):
    A, b = boxA, boxb
    if extraA is not None:
        A = np.vstack([A, np.c_[extraA, np.zeros(len(extraA))]])
        b = np.r_[b, extrab]
    return linprog(obj, A_ub=A, b_ub=b, A_eq=[np.r_[q, 0.]],
                   b_eq=[-r], bounds=bounds, method="highs")

canonical = [0, 2, 3, 5]
points, labels, margins = [], [], []
for k in canonical:
    sol = boundary_lp(W1[k], b1[k])
    assert sol.success
    points.append(sol.x[:5])
    labels.append(f"first-layer unit {k}")
    margins.append(sol.x[5])

groups = [(0, 0, 1.), (4, 0, -1.),
          (2, 1, 1.), (8, 1, -4.),
          (3, 2, 1.), (7, 2, -1.),
          (5, 3, 1.), (6, 3, -2.)]
for k in [1, 2, 3, 6]:
    feasible = []
    for signs_tuple in itertools.product([-1., 1.], repeat=4):
        signs = np.array(signs_tuple)
        active = np.zeros(9)
        active[1] = 1
        for i, j, a in groups:
            active[i] = float(a * signs[j] > 0)
        # Exact affine formula for the selected activation region.
        regionW = active[:, None] * W1
        regionb = active * b1
        q = W2[k] @ regionW
        r = W2[k] @ regionb + b2[k]
        regionA = -signs[:, None] * W1[canonical]
        regionrhs = signs * b1[canonical]
        sol = boundary_lp(q, r, regionA, regionrhs)
        if sol.success:
            feasible.append(sol)
    assert feasible, f"No boundary witness for unit {k}"
    sol = min(feasible, key=lambda result: result.fun)
    points.append(sol.x[:5])
    labels.append(f"second-layer unit {k}")
    margins.append(sol.x[5])

np.save("/work/boundary_inputs.npy", np.array(points))
print("Saved 8 random inputs and 8 LP boundary witnesses.")
for label, margin in zip(labels, margins):
    print(label, "normalized box margin:", margin)
print("EXECUTE result keys:", np.load("/work/pass_1.npz").files)
