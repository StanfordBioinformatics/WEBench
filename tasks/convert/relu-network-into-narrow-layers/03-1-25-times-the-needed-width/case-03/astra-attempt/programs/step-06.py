# WHY: Prepare diagnostic inputs only; network evaluation will occur exclusively through EXECUTE.
import numpy as np
from itertools import product
from scipy.optimize import linprog
D=np.load("/work/source_copy.npz"); E=np.load("/work/algebra1.npz")
lo,hi=D["box_lo"],D["box_hi"]; center=(lo+hi)/2; width=hi-lo
points=[]; labels=[]
for bits in product([0,1],repeat=5):
    points.append(np.where(bits,hi,lo)); labels.append("corner")
points.append(center.copy()); labels.append("center")
for j in range(5):
    for end in [lo[j],hi[j]]:
        p=center.copy(); p[j]=end
        points.append(p); labels.append("face_center")
rng=np.random.default_rng(7202602)
for p in rng.uniform(lo,hi,size=(16,5)):
    points.append(p); labels.append("random")
# LP maximizes normalized distance to box faces, subject to a source hinge equation.
for q in E["Q"]:
    Aub=[]; bub=[]
    for j in range(5):
        row=np.zeros(6); row[j]=-1; row[5]=width[j]
        Aub.append(row); bub.append(-lo[j])
        row=np.zeros(6); row[j]=1; row[5]=width[j]
        Aub.append(row); bub.append(hi[j])
    result=linprog(np.r_[np.zeros(5),-1.0],A_ub=Aub,b_ub=bub,
                   A_eq=[np.r_[q[:5],0]],b_eq=[-q[5]],
                   bounds=list(zip(lo,hi))+[(0,0.5)],method="highs")
    assert result.success
    witness=result.x[:5]
    direction=q[:5]/np.linalg.norm(q[:5])
    for sign in [0,-1,1]:
        points.append(np.clip(witness+sign*2.0**-28*direction,lo,hi))
        labels.append("first_hinge" if sign==0 else "near_first_hinge")
points=np.array(points,dtype=np.float64)
assert points.shape==(80,5)
assert np.all(points>=lo) and np.all(points<=hi)
np.save("/work/diagnostic_inputs.npy",points)
np.save("/work/diagnostic_labels.npy",np.array(labels))
for i in range(10):
    np.save(f"/work/diagnostic_{i:02d}.npy",points[8*i:8*i+8])
print("Prepared 10 batches of 8 inputs, totaling 80.")
print({label:labels.count(label) for label in sorted(set(labels))})
