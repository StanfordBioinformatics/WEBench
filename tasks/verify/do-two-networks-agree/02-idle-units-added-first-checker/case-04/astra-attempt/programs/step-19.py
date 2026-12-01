# WHY: Generate a fixed pool of exact LP witnesses at coordinate extrema of two activation regions.
import numpy as np
from scipy.optimize import linprog
s=dict(np.load("/work/algebra.npz"))
b=dict(np.load("/work/common_bounds.npz"))
R1=s["reps1"];R2=s["reps2"];n1=len(R1)
E1=R1[:,1:17];C1=R1[:,0]
E2=np.hstack([R2[:,1:17],R2[:,17:17+n1]])
regions=[("common",b["regionE"],b["regionC"]),("gate46",E2[46:47],R2[46:47,0])]
points=[]; labels=[]
for name,E,C in regions:
    A=np.vstack([np.hstack([E1,-np.eye(n1)]),-E])
    rhs=np.r_[-C1,C]
    for j in range(16):
        for sign in (-1,1):
            obj=np.zeros(16+n1);obj[j]=-sign
            res=linprog(obj,A_ub=A,b_ub=rhs,bounds=[(-1,1)]*16+[(0,None)]*n1,method="highs")
            if not res.success:raise RuntimeError(res.message)
            points.append(res.x[:16]);labels.append((name,j,sign,-res.fun))
points=np.array(points)
np.save("/work/region_extrema.npy",points)
for i in range(8):
    np.save(f"/work/region_batch_{i}.npy",points[8*i:8*i+8])
np.savez("/work/region_extrema_info.npz",labels=np.array(labels,dtype=str))
print("Fixed pool:",len(points),"witnesses")
print("Common-region first coordinates:",points[:8,:4])
