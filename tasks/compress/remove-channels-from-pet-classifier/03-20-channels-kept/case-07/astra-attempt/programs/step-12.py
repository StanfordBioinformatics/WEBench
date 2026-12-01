# WHY: Optimize and audit the revised weight-only factorization.
import sys,time
sys.path.insert(0,"/work")
from physical_compression import PhysicalTensorCompression
import numpy as np
from scipy.special import ndtr
Z=np.load("/work/analysis_weights.npz"); D=np.load("/work/tensor_design.npz")
S=np.load("/work/physical_design.npz"); M=np.load("/work/weight_metrics.npz")
model=PhysicalTensorCompression(D["C"],Z["F"],Z["sig"],Z["mu"],S["Cs"],S["weights"],Q=D["Q"])
for name in ("pairs","mixed","clusters"):
    x=np.load(f"/work/spatial_{name}.npz")["x"]
    start=time.time()
    res=model.optimize(x,maxiter=600)
    O=model.evaluate(res.x,True)
    np.savez(f"/work/physical_{name}.npz",x=res.x,**O)
    Ac=O["R"]@(Z["A"]/Z["sig"][:,None])
    L=(Z["F"]*Z["q"])@Z["A"]
    Lc=(O["P"]*ndtr(O["t"]))@Ac
    Ep=np.einsum("ict,tr->icr",(Lc-L).reshape(128,128,7),M["Rpool"])
    Lp=np.einsum("ict,tr->icr",L.reshape(128,128,7),M["Rpool"])
    print(name,"seconds",round(time.time()-start,2),"iterations",res.nit,
          "objective",O["loss"],"relative",O["loss"]/model.constant)
    print("Linear-map relative errors raw/pooled:",
          np.linalg.norm(Lc-L)/np.linalg.norm(L),np.linalg.norm(Ep)/np.linalg.norm(Lp))
    print("Tensor errors:",np.round(O["errors"],5))
    print("Thresholds:",np.round(O["t"],3))
