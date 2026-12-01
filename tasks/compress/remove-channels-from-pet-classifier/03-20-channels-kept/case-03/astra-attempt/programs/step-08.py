# WHY: Refine and select using only the fixed robust weight-tensor objective.
import numpy as np,sys,time
sys.path.insert(0,"/work")
from robust_compress import RobustWeightCompression
from tensor_compress import WeightTensorCompression
D=np.load("/work/objective.npz"); G=np.load("/work/geometry.npz")
S=np.load("/work/robust_settings.npz")
obj=RobustWeightCompression([G[str(n)] for n in S["names"]],S["probabilities"],
                           D["H"],D["M"],D["t"])
best=np.inf
for seed in range(6):
    Z=np.load(f"/work/decomposition_{seed}.npz")
    z=obj.pack(Z["Pmix"],Z["t"])
    begin=time.time()
    result=obj.optimize(z,maxiter=1200)
    det=obj.evaluate(result.x,detail=True)
    np.savez(f"/work/robust_decomposition_{seed}.npz",z=result.x,**det)
    print("seed",seed,"objective",result.fun,"iterations",result.nit,
          "seconds",round(time.time()-begin,2))
    if result.fun<best:
        best=result.fun
        np.savez("/work/final_decomposition.npz",z=result.x,seed=seed,**det)
Z=np.load("/work/final_decomposition.npz")
print("Selected seed",Z["seed"],"weight objective",Z["objective"])
print("Thresholds",np.round(Z["t"],4))
print("Outgoing norm",np.linalg.norm(Z["B"]),"bias correction norm",np.linalg.norm(Z["bias"]))
