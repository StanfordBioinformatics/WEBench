# WHY: Optimize the stated weight-only decomposition; select by weight tensors, never behavior.
import numpy as np, sys, time
sys.path.insert(0,"/work")
from tensor_compress import WeightTensorCompression
D=np.load("/work/objective.npz")
obj=WeightTensorCompression(D["R"],D["H"],D["M"],D["t"])
best=np.inf
for seed in range(6):
    begin=time.time()
    z=obj.seed(seed)
    result=obj.optimize(z,maxiter=1000)
    det=obj.evaluate(result.x,detail=True)
    np.savez(f"/work/decomposition_{seed}.npz",z=result.x,**det)
    print("seed",seed,"initial",obj.evaluate(z)[0],"final",result.fun,
          "iterations",result.nit,"seconds",round(time.time()-begin,2),
          "status",result.message)
    print("thresholds",np.round(det["t"],3),
          "mix norms",np.round(np.linalg.norm(det["Pmix"],axis=1),3),
          "outgoing norm",np.linalg.norm(det["B"]))
    if result.fun<best:
        best=result.fun
        np.savez("/work/best_decomposition.npz",z=result.x,seed=seed,**det)
print("Best relative weight-tensor objective:",best)
