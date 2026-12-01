# WHY: Factor weight tensors under an algebraic downstream-path metric, with no behavioral targets.
import sys,time
sys.path.insert(0,"/work")
import numpy as np
from tensor_factor import TensorFactor
P=np.load("/work/tensor_setup.npz")
L=np.load("/work/downstream_metric.npz")["L"]
weighted=L@P["D"]
tf=TensorFactor(P["X"],weighted,P["t"],nonlinear=0.5,ridge=0.001)
plain=TensorFactor(P["X"],P["D"],P["t"],nonlinear=0.5,ridge=0.001)
z0=np.load("/work/tensor_best.npz")["z"]
best=None
for seed in [-1,2,8,16,25,31,45,57]:
    res=tf.optimize(seed=max(seed,0),maxiter=800,z0=z0 if seed==-1 else None)
    val,C,t,Ew,detail=tf.evaluate(res.x,True)
    unweighted,C,t,E,udetail=plain.evaluate(res.x,True)
    print("seed",seed,"iterations",res.nit,"weighted loss",val,
          "weighted fraction",val/detail["base"],"plain fraction",unweighted/udetail["base"],
          "threshold min/median/max",t.min(),np.median(t),t.max(),flush=True)
    if best is None or val<best[0]:
        best=(val,res.x,C,t,E)
np.savez("/work/tensor_downstream.npz",objective=best[0],z=best[1],C=best[2],t=best[3],E=best[4])
