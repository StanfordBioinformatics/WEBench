# WHY: Optimize the spatially refined weight-product objective, without network evaluations.
import sys,time
sys.path.insert(0,"/work")
import numpy as np
from scipy.optimize import minimize
from spatial_compressor import SpatialCompressor
sc=SpatialCompressor()
bounds=[(None,None)]*2560+[(-1.5,4.0)]*20
for startname in ["task_pair","task_warm","task_rotate"]:
    x=np.load("/work/opt_"+startname+".npy")
    start=time.time()
    res=minimize(sc.objective,x,jac=True,method="L-BFGS-B",bounds=bounds,
        options={"maxiter":800,"maxcor":30,"ftol":2e-11,"gtol":1e-5,"maxls":30})
    name="spatial_"+startname
    np.save("/work/opt_"+name+".npy",res.x)
    info=sc.save(res.x,"/work/candidate_"+name+".npz")
    print(name,"loss",res.fun,"relative",res.fun/sc.const,"iterations",res.nit,
          "evaluations",res.nfev,"seconds",time.time()-start,"status",res.message,flush=True)
    print("tensor losses",np.round(info[1],4),"fc1/conv norms",info[2:],flush=True)
    print("thresholds",np.round(res.x[2560:],3),flush=True)
