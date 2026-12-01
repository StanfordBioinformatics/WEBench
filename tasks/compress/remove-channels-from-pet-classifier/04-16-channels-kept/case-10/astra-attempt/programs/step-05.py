# WHY: Optimize only matrix/tensor reconstruction errors computed from the supplied weights.
import sys, time
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0,"/work")
import tensor_compress as tc
bounds=[(None,None)]*(2*16*128)+[(-1.5,4.0)]*16
best=None
for t0 in [0.35,1.0,2.5]:
    start=time.time()
    x=tc.svd_start(t0)
    r=minimize(tc.objective,x,jac=True,method="L-BFGS-B",bounds=bounds,
               options={"maxiter":1800,"maxcor":25,"ftol":1e-11,"gtol":2e-5,"maxls":40})
    detail=tc.objective(r.x,True)
    print("start",t0,"seconds",round(time.time()-start,2),"success",r.success,
          "iterations",r.nit,"loss",detail,"message",r.message,flush=True)
    print("thresholds",tc.unpack(r.x)[-1],flush=True)
    np.savez("/work/tensor_svd_"+str(t0)+".npz",x=r.x,loss=r.fun)
    if best is None or r.fun<best.fun:
        best=r
np.savez("/work/tensor_best.npz",x=best.x,loss=best.fun)
