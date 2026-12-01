# WHY: Optimize only weight-tensor reconstruction residuals; no network inputs or behavior are used.
import sys, time, numpy as np
sys.path.insert(0,"/work")
from tensor_compression import TensorCompression
from scipy.optimize import minimize
obj=TensorCompression(blend=.75,P=6,ridge=2e-4)
best=None
for seed in [0,1,2,3]:
    x=obj.initial(seed)
    start=time.time()
    result=minimize(obj.evaluate,x,jac=True,method="L-BFGS-B",
                    bounds=[(None,None)]*(28*128)+[(-1,1.5)]*28,
                    options={"maxiter":1800,"ftol":2e-11,"gtol":1e-6,"maxls":30,"maxcor":20})
    r=obj.save(result.x,f"/work/tensor_seed{seed}.npz")
    np.save(f"/work/tensor_seed{seed}_params.npy",result.x)
    print("seed",seed,"seconds",round(time.time()-start,2),"iterations",result.nit,
          "status",result.message,"objective",r["value"])
    print("relative tensor errors",r["relative"],"B norm",r["normB"],
          "threshold quantiles",np.quantile(r["t"],[0,.1,.5,.9,1]),
          "gradient",r["grad"])
    if best is None or r["value"]<best[0]:
        best=(r["value"],seed,result.x)
np.save("/work/tensor_best_params.npy",best[2])
obj.save(best[2],"/work/tensor_best.npz")
print("Best by weight objective:",best[:2])
