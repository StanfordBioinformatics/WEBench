# WHY: Obtain whole-box LP witnesses on switching planes and summarize existing EXECUTE measurements; no networks are run here.
import numpy as np
from scipy.optimize import linprog
D=np.load("/work/source_arrays.npz")
E=np.load("/work/algebra.npz")
lo,hi=D["box_lo"],D["box_hi"]
width=hi-lo
Aub=np.vstack((np.column_stack((-np.eye(5),width)),
               np.column_stack((np.eye(5),width))))
bub=np.r_[-lo,hi]
points=[]
for j,(a,b) in enumerate(zip(E["B"],E["d"])):
    res=linprog(np.r_[np.zeros(5),-1.],A_ub=Aub,b_ub=bub,
                A_eq=np.r_[a,0.][None,:],b_eq=[-b],
                bounds=list(zip(lo,hi))+[(0,.5)],method="highs")
    assert res.success, res.message
    points.append(res.x[:5])
    print("Switching plane",j,"LP box-margin:",res.x[5],
          "equality residual:",res.eqlin.residual)
points.append((lo+hi)/2)
np.save("/work/switching_witnesses.npy",np.array(points))
worst_abs=0.; worst_scaled=0.
for i in range(1,5):
    p=np.load(f"/work/pass_{i}.npz")
    s=p["source__outputs"]; a=p["answer__outputs"]
    err=abs(a-s)
    worst_abs=max(worst_abs,float(err.max()))
    worst_scaled=max(worst_scaled,float((err/np.maximum(1,abs(s))).max()))
print("Passes 1-4, 32 corners:")
print("maximum absolute difference:",worst_abs)
print("maximum difference / max(1,|source|):",worst_scaled)
