# WHY: Compare saved EXECUTE outputs only, and obtain additional hinge inputs by
# full-box LP constraints. No network is evaluated and no weights are changed.
import numpy as np
from scipy.optimize import linprog
max_abs=0.0; max_rel=0.0; count=0
for i in range(1,10):
    p=np.load(f"/work/pass_{i}.npz")
    src=p["source__outputs"]; ans=p["answer__outputs"]
    err=abs(src-ans)
    max_abs=max(max_abs,float(err.max()))
    max_rel=max(max_rel,float((err/np.maximum(1,abs(src))).max()))
    count+=len(src)
print("Passes 1-9:",count,"inputs; max absolute error",max_abs,
      "; max relative error",max_rel)
D=np.load("/work/source_weights.npz"); R=np.load("/work/reduced2.npz")
P=np.load("/work/reduced1.npz")["P"]
lo,hi=D["box_lo"],D["box_hi"]
bounds=list(zip(lo,hi))
trow=R["lin"][2]; toffset=R["offset"].ravel()[2]
rmin=linprog(trow,bounds=bounds,method="highs")
rmax=linprog(-trow,bounds=bounds,method="highs")
assert rmin.success and rmax.success
points=[]
for threshold in [2.5,4.25]:
    res=linprog(P[0],A_eq=trow[None,:],b_eq=[threshold-toffset],
                bounds=bounds,method="highs")
    assert res.success
    x=res.x
    points.extend([x,
        (1-2.0**-30)*x+2.0**-30*rmin.x,
        (1-2.0**-30)*x+2.0**-30*rmax.x,
        (1-2.0**-45)*x+2.0**-45*rmax.x])
np.save("/work/test_9.npy",np.clip(np.array(points),lo,hi))
print("Prepared eight folded-hinge inputs in /work/test_9.npy")
