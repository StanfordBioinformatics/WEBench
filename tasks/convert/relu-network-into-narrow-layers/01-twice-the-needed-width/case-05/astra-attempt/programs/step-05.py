# WHY: Prepare EXECUTE inputs using the box and affine-hyperplane LP witnesses.
# No source or target network is evaluated.
import numpy as np
from itertools import product
from scipy.optimize import linprog
S=np.load("/work/source_arrays.npz")
D=np.load("/work/design_certificate.npz")
lo,hi=S["box_lo"],S["box_hi"]
rng=np.random.default_rng(401728)
points=[]; labels=[]
for bits in product([0,1],repeat=5):
    points.append(np.where(bits,hi,lo)); labels.append("corner")
for _ in range(8):
    points.append(rng.uniform(lo,hi)); labels.append("random")
for j in range(5):
    for side in [0,1]:
        x=rng.uniform(lo,hi)
        x[j]=(lo if side==0 else hi)[j]
        points.append(x); labels.append("face")
width=hi-lo
Aub=np.vstack([
    np.column_stack([np.eye(5),width]),
    np.column_stack([-np.eye(5),width])
])
bub=np.r_[hi,-lo]
lp_slacks=[]
for r in D["r1"]:
    a=S["src_W1"][r]; b=S["src_b1"][r]
    res=linprog(np.r_[np.zeros(5),-1.0],A_ub=Aub,b_ub=bub,
                A_eq=np.r_[a,0.0][None,:],b_eq=[-b],
                bounds=list(zip(lo,hi))+[(0,0.5)],method="highs")
    assert res.success
    witness=res.x[:5]
    direction=a/np.linalg.norm(a)
    for sign in [0,1,-1]:
        points.append(witness+sign*(2.0**-30)*direction)
        labels.append(f"first_affine_zero_{int(r)}_{sign}")
    lp_slacks.append(res.x[5])
points.append((lo+hi)/2); labels.append("box_center")
points=np.asarray(points,dtype=np.float64)
assert points.shape==(72,5)
assert np.all(points>=lo) and np.all(points<=hi)
for k in range(9):
    np.save(f"/work/test_inputs_{k:02d}.npy",points[8*k:8*k+8])
np.savez("/work/diagnostic_manifest.npz",points=points,labels=np.asarray(labels))
print("Saved 9 batches of 8 points each.")
print("LP interior-slack optima:",lp_slacks)
print("Kinds:", {k:labels.count(k) for k in ["corner","random","face","box_center"]},
      "plus 21 hyperplane/nearby points")
