# WHY: Refine the weight-only design with a blended downstream metric and a longer coefficient expansion.
import numpy as np,sys,time
sys.path.insert(0,"/work")
from boundary_compression import BoundaryTensorCompression
Z=np.load("/work/analysis_weights.npz"); B=np.load("/work/boundary_metrics.npz")
Q=np.load("/work/downstream_metric.npz")["Q"]
model=BoundaryTensorCompression(B["Cref"],Z["F"],Z["sig"],Z["mu"],
       B["Ccov"],B["Gphys"],B["delta"],B["posweights"],Q=Q,degree=24)
starts=[("pairs","/work/boundary_pairs.npz"),
        ("clusters","/work/boundary_clusters.npz"),
        ("linear","/work/search_linear_0.6.npz")]
for name,path in starts:
    O=np.load(path)
    x=model.from_R(O["R"],O["t"])
    start=time.time()
    res=model.optimize(x,maxiter=700)
    a=model.evaluate(res.x,True)
    np.savez(f"/work/finalopt_{name}.npz",x=res.x,**a)
    print(name,"seconds",round(time.time()-start,2),"iterations",res.nit,
          "loss",a["loss"],"source norm",model.constant,"relative",a["loss"]/model.constant)
    print("Tensor errors degrees 0..8:",np.round(a["errors"][:9],5),
          "remaining",a["errors"][9:].sum())
    print("Thresholds:",np.round(a["t"],3))
    print("Condition:",a["condition"])
