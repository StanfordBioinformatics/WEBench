# WHY: Optimise the explicit padded-and-pooled weight tensors.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import sys,time,numpy as np
from scipy.optimize import minimize
sys.path.insert(0,"/work")
import pooled_compress as T
bounds=[(None,None)]*(T.k*T.dim)+[(-.7,1.5)]*T.k
files=["/work/best_out_x.npy","/work/out_opt_2.npz","/work/out_opt_4.npz","/work/best_tensor_x.npy"]
best=None; start=time.time()
for j,path in enumerate(files):
    obj=np.load(path)
    old=obj if isinstance(obj,np.ndarray) else obj["x"]
    x=T.from_old(old)
    res=minimize(T.calc,x,jac=True,method="L-BFGS-B",bounds=bounds,
                 options={"maxiter":800,"ftol":2e-11,"gtol":2e-6,"maxcor":30,"maxls":30})
    np.savez(f"/work/pooled_opt_{j}.npz",x=res.x,loss=res.fun)
    info=T.save_candidate(res.x,f"/work/pooled_{j}.npz")
    print("start",j,"iterations",res.nit,"loss",res.fun,"relative",info["relative"],
          "elapsed",round(time.time()-start,1),"status",res.message,flush=True)
    print("terms",np.round(info["terms"],5),
          "threshold quantiles",np.round(np.quantile(info["threshold"],[0,.25,.5,.75,1]),3),flush=True)
    if best is None or res.fun<best[0]:
        best=(res.fun,j)
        np.save("/work/best_pooled_x.npy",res.x)
print("Selected by pooled weight objective",best)
T.save_candidate(np.load("/work/best_pooled_x.npy"),"/work/answer.npz")
