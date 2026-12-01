# WHY: Refine compression using only the fixed pooled/multiscale weight-tensor objective.
import sys,time
sys.path.insert(0,"/work")
from spatial_compression import SpatialTensorCompression
import numpy as np
Z=np.load("/work/analysis_weights.npz"); D=np.load("/work/tensor_design.npz")
S=np.load("/work/pooling_metrics.npz"); SD=np.load("/work/spatial_design.npz")
model=SpatialTensorCompression(D["C"],Z["F"],Z["sig"],Z["mu"],S["Cs"],SD["weights"],Q=D["Q"])
starts=[("pairs",np.load("/work/opt_pairs.npz")["x"]),
        ("mixed",np.load("/work/opt_mixed.npz")["x"]),
        ("clusters",np.load("/work/opt_clusters.npz")["x"])]
for name,x in starts:
    start=time.time()
    res=model.optimize(x,maxiter=550)
    a=model.evaluate(res.x,True)
    np.savez(f"/work/spatial_{name}.npz",x=res.x,**a)
    print(name,"seconds",round(time.time()-start,2),"iterations",res.nit,
          "loss",round(a["loss"],6),"relative",a["loss"]/model.constant,res.message)
    print("Tensor errors:",np.round(a["errors"],4))
    print("Thresholds:",np.round(a["t"],3))
    print("Output column norms:",np.round(np.linalg.norm(a["P"],axis=0),3))
