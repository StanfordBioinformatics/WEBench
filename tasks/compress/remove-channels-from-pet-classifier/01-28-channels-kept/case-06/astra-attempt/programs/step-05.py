# WHY: Optimize only the explicitly defined source-weight tensor reconstruction.
import sys,time
sys.path.insert(0,"/work")
import numpy as np
from tensor_factor import TensorFactor
P=np.load("/work/tensor_setup.npz")
tf=TensorFactor(P["X"],P["D"],P["t"],nonlinear=0.5,ridge=0.001)
best=None
start=time.time()
for seed in [1,7,19]:
    res=tf.optimize(seed=seed,maxiter=650)
    val,C,t,E,details=tf.evaluate(res.x,True)
    print("seed",seed,"iterations",res.nit,"success",res.success,
          "objective",val,"fraction",val/details["base"],
          "threshold range",t.min(),np.median(t),t.max(),
          "outgoing norm",np.linalg.norm(E),"seconds",time.time()-start,flush=True)
    np.savez(f"/work/tensor_run_{seed}.npz",z=res.x,C=C,t=t,E=E,objective=val)
    if best is None or val<best[0]:
        best=(val,res.x,C,t,E)
np.savez("/work/tensor_best.npz",objective=best[0],z=best[1],C=best[2],t=best[3],E=best[4])
