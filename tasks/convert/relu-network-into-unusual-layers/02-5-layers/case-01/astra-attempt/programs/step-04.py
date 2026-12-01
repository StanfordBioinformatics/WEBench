# WHY: Bound floating-point error using weight magnitudes, and generate test
# inputs without evaluating either network. Boundary points are LP witnesses.
import numpy as np
from scipy.optimize import linprog

S = np.load("/work/source_arrays.npz")
T = np.load("/work/answer.npz")
D = np.load("/work/conversion_design.npz")
u = 2.0**-53

def affine_roundoff(A, b, magnitude, error):
    # Conservative dot-product bound, including separate products/additions.
    n = A.shape[1]
    gamma = (2*n+2)*u/(1-(2*n+2)*u)
    mag = np.abs(A) @ magnitude + np.abs(b)
    err = np.abs(A) @ error + gamma*(np.abs(A) @ (magnitude+error)+np.abs(b))
    return mag, err

xm = np.maximum(np.abs(S["box_lo"]),np.abs(S["box_hi"]))
m, er = xm.copy(), np.zeros(3)
for k in [1,2]:
    m, er = affine_roundoff(S[f"src_W{k}"],S[f"src_b{k}"],m,er)
    # ReLU is 1-Lipschitz and introduces no additional rounding.
m, source_roundoff = affine_roundoff(S["src_V"],S["src_c"],m,er)

m, er = xm.copy(), np.zeros(3)
for k in range(1,6):
    A = T["A3"] if k == 4 else T[f"A{k}"]
    m, er = affine_roundoff(A,T[f"b{k}"],m,er)
    if k in (1,5):
        # Conservative small-argument sine rounding allowance.
        er = er + 4*u*(m+er)
    elif k == 2:
        assert np.max(m+er) < 1
        # Triangle is exactly absolute value in this range.
    elif k == 4:
        print("Magnitude-only softsign input bound:", np.max(m+er))
        er = er + 4*u*(m+er)
    print("Target layer", k, "magnitude bound", float(np.max(m)),
          "roundoff bound", float(np.max(er)))
m, target_roundoff = affine_roundoff(T["V"],T["c"],m,er)
print("Source roundoff bound:", source_roundoff)
print("Target roundoff bound:", target_roundoff)
print("Combined roundoff bound:", source_roundoff+target_roundoff)

rng = np.random.default_rng(813742)
random_points = rng.uniform(S["box_lo"],S["box_hi"],size=(8,3))
np.save("/work/random_points.npy",random_points)

# Maximize distance r from all six box faces, subject to W1[j] x+b1[j]=0.
lo, hi = S["box_lo"],S["box_hi"]
Aub = np.vstack((np.column_stack((np.eye(3),np.ones(3))),
                 np.column_stack((-np.eye(3),np.ones(3)))))
bub = np.concatenate((hi,-lo))
boundary_points = []
for j in [0,1,3,4,5,6,8,12]:
    aeq = np.r_[S["src_W1"][j],0.0][None,:]
    result = linprog([0.,0.,0.,-1.], A_ub=Aub, b_ub=bub,
                     A_eq=aeq,b_eq=[-S["src_b1"][j]],
                     bounds=[(None,None)]*3+[(0,None)],method="highs")
    assert result.success
    boundary_points.append(result.x[:3])
boundary_points = np.array(boundary_points)
np.save("/work/boundary_points.npy",boundary_points)
print("Saved 8 random points and 8 LP boundary witnesses.")
