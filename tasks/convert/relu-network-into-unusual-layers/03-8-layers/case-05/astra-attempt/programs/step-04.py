# WHY: Generate validation inputs, using randomness and whole-box LP witnesses.
# No source or target outputs or hidden activations are computed here.
import numpy as np
from scipy.optimize import linprog

S = np.load("/work/source_arrays.npz")
W1, b1 = S["src_W1"], S["src_b1"]
W2, b2 = S["src_W2"], S["src_b2"]
lo, hi = S["box_lo"], S["box_hi"]
rad = (hi-lo)/2
rng = np.random.default_rng(20260217)

random_points = rng.uniform(lo, hi, size=(8,3))
face_points = rng.uniform(lo, hi, size=(8,3))
for i in range(8):
    axis = i % 3
    face_points[i,axis] = lo[axis] if (i//3)%2==0 else hi[axis]
np.save("/work/test_random.npy", random_points)
np.save("/work/test_faces.npy", face_points)

# Maximize a dimensionless interior margin t subject to a hyperplane equality.
box_A = np.vstack([np.column_stack([np.eye(3),rad]),
                   np.column_stack([-np.eye(3),rad])])
box_b = np.concatenate([hi,-lo])
obj = np.array([0.,0.,0.,-1.])
var_bounds = [(None,None)]*3+[(0.,1.)]

def witness(A, b, normal=None, intercept=None):
    kw = {}
    if normal is not None:
        kw["A_eq"] = np.array([np.r_[normal,0.]])
        kw["b_eq"] = np.array([-intercept])
    return linprog(obj, A_ub=A, b_ub=b, bounds=var_bounds,
                   method="highs", **kw)

witnesses = []
for j in range(7):
    res = witness(box_A,box_b,W1[j],b1[j])
    if res.success and res.x[3]>1e-7:
        witnesses.append((f"first_{j}",res.x[:3].copy(),W1[j].copy(),res.x[3]))

# Enumerate full-dimensional first-layer activation regions by inequalities.
regions = []
row_scale = np.sum(np.abs(W1)*rad,axis=1)
for code in range(1<<7):
    mask = np.array([(code>>i)&1 for i in range(7)],dtype=float)
    signs = 2*mask-1
    A = np.vstack([box_A,np.column_stack([-signs[:,None]*W1,row_scale])])
    b = np.r_[box_b,signs*b1]
    res = witness(A,b)
    if res.success and res.x[3]>1e-7:
        regions.append((mask,A,b))

best = {}
for mask,A,b in regions:
    P = W2@(mask[:,None]*W1)
    r = W2@(mask*b1)+b2
    for j in range(13):
        if not np.any(P[j]):
            continue
        res = witness(A,b,P[j],r[j])
        if res.success and res.x[3]>1e-7:
            if j not in best or res.x[3]>best[j][3]:
                best[j]=(f"second_{j}",res.x[:3].copy(),P[j].copy(),res.x[3])
witnesses.extend(best[j] for j in sorted(best))

unique = []
for item in witnesses:
    if not any(np.max(np.abs(item[1]-prev[1]))<1e-8 for prev in unique):
        unique.append(item)
assert len(unique)>=8, len(unique)
selected = unique[:8]
boundary_points = np.array([item[1] for item in selected])
near_points = boundary_points.copy()
for i,(_,point,normal,margin) in enumerate(selected):
    near_points[i] += (-1 if i%2 else 1)*1e-9*normal/np.linalg.norm(normal)
near_points = np.clip(near_points,lo,hi)
np.save("/work/test_boundaries.npy",boundary_points)
np.save("/work/test_near_boundaries.npy",near_points)
print("Full-dimensional activation regions:",len(regions))
print("Unique boundary witnesses:",len(unique))
print("Selected boundary labels and LP margins:",
      [(item[0],float(item[3])) for item in selected])

P = np.load("/work/pass_1.npz")
print("Pass 1 saved arrays:",P.files)
