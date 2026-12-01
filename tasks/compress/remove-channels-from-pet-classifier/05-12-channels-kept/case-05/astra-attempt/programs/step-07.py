# WHY: Optimize the stated weight-tensor objective; selection uses weight reconstruction error only.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys,time
sys.path.insert(0,"/work")
import numpy as np
from scipy.optimize import minimize
from tensor_opt import Problem
prob=Problem()
U=prob.U
def initialize(seed):
    rng=np.random.default_rng(seed)
    weights=np.sum(prob.Target**2,axis=0)
    centers=[int(rng.choice(128,p=weights/weights.sum()))]
    for _ in range(11):
        dist=np.maximum(1-np.max(U@U[centers].T,axis=1),0)
        p=weights*dist
        centers.append(int(rng.choice(128,p=p/p.sum())))
    R=U[centers].copy()
    for _ in range(40):
        labels=(U@R.T).argmax(1)
        for j in range(12):
            mask=labels==j
            if mask.any():
                R[j]=np.sum(U[mask]*weights[mask,None],axis=0)
                R[j]/=np.linalg.norm(R[j])
    return R
records=[]
for seed in [12,43,91,207]:
    start=time.time()
    R=initialize(seed)
    initial=prob.calc(R.ravel())[0]
    res=minimize(prob.calc,R.ravel(),jac=True,method="L-BFGS-B",
                 options={"maxiter":600,"ftol":1e-11,"gtol":2e-7,"maxcor":20,"maxls":35})
    loss,R,P,Kcc=prob.calc(res.x,detail=True)
    np.savez(f"/work/tensor_seed{seed}.npz",R=R,P=P,loss=loss,Kcc=Kcc)
    records.append((loss,seed))
    print("seed",seed,"initial",initial,"final",loss,"iterations",res.nit,
          "seconds",round(time.time()-start,1),"status",res.message,flush=True)
best=min(records)
open("/work/best_tensor_seed.txt","w").write(str(best[1]))
print("best weight-only result",best)
