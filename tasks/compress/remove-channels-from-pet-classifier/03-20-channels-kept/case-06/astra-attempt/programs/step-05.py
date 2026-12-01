# WHY: Optimise only the joint weight-tensor decomposition, with no behavioural data.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import sys,time
sys.path.insert(0,"/work")
import numpy as np
from scipy.optimize import minimize
import tensor_compress as T
bounds=[(None,None)]*(T.k*T.dim)+[(-.7,1.5)]*T.k
best=None
start=time.time()
for seed in [1,2,3,4]:
    x=T.init(seed)
    res=minimize(T.calc,x,jac=True,method="L-BFGS-B",bounds=bounds,
                 options={"maxiter":1200,"ftol":1e-11,"gtol":1e-6,"maxcor":25,"maxls":40})
    np.savez(f"/work/tensor_opt_{seed}.npz",x=res.x,loss=res.fun)
    stats=T.save_candidate(res.x,f"/work/tensor_{seed}.npz")
    print("seed",seed,"iterations",res.nit,"loss",res.fun,"relative",stats["relative"],
          "seconds",round(time.time()-start,1),"status",res.message)
    print("terms",np.round(stats["terms"],5))
    print("thresholds",np.round(stats["threshold"],3))
    print("mapping/output norm quantiles",np.quantile(stats["mapnorm"],[0,.5,1]),
          np.quantile(stats["outnorm"],[0,.5,1]))
    if best is None or res.fun<best[0]:
        best=(res.fun,seed)
        np.save("/work/best_tensor_x.npy",res.x)
print("Best weight-only objective",best)
T.save_candidate(np.load("/work/best_tensor_x.npy"),"/work/answer.npz")
