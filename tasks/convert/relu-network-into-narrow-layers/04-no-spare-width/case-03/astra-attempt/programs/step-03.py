# WHY: LP bounds over the full box's activation regions certify stable source units.
import numpy as np, itertools
from scipy.optimize import linprog
D=np.load("/work/source_arrays.npz"); E=np.load("/work/algebra1.npz")
T=E["T1"]; d=E["d1"]; F=E["F2"]; q=len(d)
bounds=list(zip(D["box_lo"],D["box_hi"]))
mins=np.full(13,np.inf); maxs=np.full(13,-np.inf)
regions=[]
for signs in itertools.product([-1.,1.],repeat=q):
    s=np.array(signs)
    C=-s[:,None]*T; r=s*d
    feasible=linprog(np.zeros(5),A_ub=C,b_ub=r,bounds=bounds,method="highs")
    if not feasible.success: continue
    P=F[:,:q]@(s[:,None]*T)+F[:,q:q+5]
    k=F[:,:q]@(s*d)+F[:,-1]
    regions.append((s,P,k))
    for i in range(13):
        mn=linprog(P[i],A_ub=C,b_ub=r,bounds=bounds,method="highs")
        mx=linprog(-P[i],A_ub=C,b_ub=r,bounds=bounds,method="highs")
        if not mn.success or not mx.success: raise RuntimeError("LP failed")
        mins[i]=min(mins[i],mn.fun+k[i])
        maxs[i]=max(maxs[i],-mx.fun+k[i])
print("feasible first-layer sign regions:",len(regions))
for i in range(13): print(i,mins[i],maxs[i])
np.savez("/work/region_bounds.npz",signs=np.array([r[0] for r in regions]),
         pre2_A=np.array([r[1] for r in regions]),pre2_b=np.array([r[2] for r in regions]),
         pre2_lo=mins,pre2_hi=maxs)
