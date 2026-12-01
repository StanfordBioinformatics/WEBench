# WHY: Optimize padding-aware weight tensors and compare their algebraic approximation errors.
import numpy as np,sys,time
sys.path.insert(0,"/work")
from boundary_compression import BoundaryTensorCompression
Z=np.load("/work/analysis_weights.npz"); D=np.load("/work/tensor_design.npz")
B=np.load("/work/boundary_metrics.npz")
model=BoundaryTensorCompression(B["Cref"],Z["F"],Z["sig"],Z["mu"],
       B["Ccov"],B["Gphys"],B["delta"],B["posweights"],Q=D["Q"])
for name in ("pairs","mixed","clusters"):
    O=np.load(f"/work/physical_{name}.npz")
    x=model.from_R(O["R"],O["t"])
    start=time.time()
    res=model.optimize(x,maxiter=500)
    a=model.evaluate(res.x,True)
    np.savez(f"/work/boundary_{name}.npz",x=res.x,**a)
    print(name,"seconds",round(time.time()-start,2),"iterations",res.nit,
          "loss",a["loss"],"relative",a["loss"]/model.constant)
    print("Tensor errors:",np.round(a["errors"],5))
    print("Thresholds:",np.round(a["t"],3))
    print("Per-row candidate variance ranges:",
          np.round(np.percentile(a["candidate_variances"],[0,50,100],axis=1).T,3))
