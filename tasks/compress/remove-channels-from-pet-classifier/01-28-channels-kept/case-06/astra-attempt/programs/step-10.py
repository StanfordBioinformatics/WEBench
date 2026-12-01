# WHY: Minimize the shared weight-tensor reconstruction across the three predefined weight metrics.
import sys,time
sys.path.insert(0,"/work")
import numpy as np
from multi_tensor import MultiTensorFactor
P=np.load("/work/tensor_setup.npz")
M=np.load("/work/multi_setup.npz")
L=np.load("/work/downstream_metric.npz")["L"]
tf=MultiTensorFactor(M["Xs"],M["Bs"],L@P["D"],P["t"],M["masses"])
plain=MultiTensorFactor(M["Xs"],M["Bs"],P["D"],P["t"],M["masses"])
z0=np.load("/work/tensor_downstream.npz")["z"]
best=None
start=time.time()
for seed in [-1,4,12,22,36,49]:
    res=tf.optimize(seed=max(seed,0),maxiter=800,z0=z0 if seed==-1 else None)
    val,C,t,Ew,detail=tf.evaluate(res.x,True)
    uval,C,t,E,udetail=plain.evaluate(res.x,True)
    print("seed",seed,"iterations",res.nit,"weighted loss",val,
          "weighted fraction",val/detail["base"],"plain fraction",uval/udetail["base"],
          "threshold min/median/max",t.min(),np.median(t),t.max(),
          "seconds",time.time()-start,flush=True)
    if best is None or val<best[0]:
        best=(val,res.x,C,t,E,udetail["mean"])
np.savez("/work/tensor_multi.npz",objective=best[0],z=best[1],C=best[2],t=best[3],E=best[4],mean=best[5])
