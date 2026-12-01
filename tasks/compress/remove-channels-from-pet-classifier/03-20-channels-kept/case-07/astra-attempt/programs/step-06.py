# WHY: Optimize algebraic weight-tensor factorizations; selection uses no network behavior.
import sys,time
sys.path.insert(0,"/work")
from tensor_compression import TensorCompression
import numpy as np
Z=np.load("/work/analysis_weights.npz")
D=np.load("/work/tensor_design.npz")
model=TensorCompression(D["C"],Z["F"],Z["sig"],Z["mu"],Q=D["Q"])
for kind,seed in [("pairs",0),("clusters",0),("mixed",1)]:
    start=time.time()
    res=model.optimize(model.init(kind,seed),maxiter=450)
    a=model.evaluate(res.x,True)
    np.savez(f"/work/opt_{kind}.npz",x=res.x,**a)
    print(kind,"time",round(time.time()-start,2),"iterations",res.nit,
          "objective",a["loss"],"message",res.message)
    print("Per-degree tensor errors:",np.round(a["errors"],5))
    print("Thresholds:",np.round(a["t"],3))
    print("Output column norms:",np.round(np.linalg.norm(a["P"],axis=0),3))
    print("Gram condition:",a["condition"])
