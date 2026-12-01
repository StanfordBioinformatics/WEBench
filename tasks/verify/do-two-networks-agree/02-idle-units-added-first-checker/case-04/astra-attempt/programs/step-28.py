# WHY: Generate a predetermined family of LP domain extrema using weight-derived directions, not EXECUTE results.
import numpy as np,time
from scipy.optimize import linprog
s=dict(np.load("/work/algebra.npz"));b=dict(np.load("/work/common_bounds.npz"))
R1=s["reps1"];n1=len(R1)
A=np.vstack([np.hstack([R1[:,1:17],-np.eye(n1)]),-b["regionE"]])
rhs=np.r_[-R1[:,0],b["regionC"]]
bounds=[(-1,1)]*16+[(0,None)]*n1
points=[];info=[]
t0=time.time()
for k in range(128):
    direction=R1[k,1:17]
    for sign in (1,-1):
        obj=np.r_[-sign*direction,np.zeros(n1)]
        res=linprog(obj,A_ub=A,b_ub=rhs,bounds=bounds,method="highs")
        if not res.success:raise RuntimeError(res.message)
        points.append(res.x[:16]);info.append((k,sign,-res.fun))
points=np.array(points)
np.save("/work/weight_extrema.npy",points)
np.save("/work/weight_extrema_info.npy",np.array(info))
for i in range(32):
    np.save(f"/work/weight_batch_{i}.npy",points[8*i:8*i+8])
print("Generated",len(points),"fixed LP witnesses in",time.time()-t0,"seconds")
print("All in box:",np.all(np.abs(points)<=1))
