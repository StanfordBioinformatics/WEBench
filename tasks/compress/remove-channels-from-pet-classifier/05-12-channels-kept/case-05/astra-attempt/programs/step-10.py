# WHY: Refine candidate weights using only the fixed bias-dependent weight-tensor objective.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys,time
sys.path.insert(0,"/work")
import numpy as np
from scipy.optimize import minimize
from bias_opt import BiasProblem
prob=BiasProblem()
bounds=[(None,None)]*1536+[(-1.,4.)]*12
starts=[]
for seed in [12,43,91,207]:
    R=np.load(f"/work/tensor_seed{seed}.npz")["R"]
    starts.append((str(seed),R,np.full(12,.5)))
_,_,vh=np.linalg.svd(prob.Target@prob.U,full_matrices=False)
starts.append(("svd",vh[:12],np.full(12,1.5)))
records=[]
for name,R,t in starts:
    start=time.time()
    z=np.r_[R.ravel(),t]
    initial=prob.calc(z)[0]
    res=minimize(prob.calc,z,jac=True,method="L-BFGS-B",bounds=bounds,
                 options={"maxiter":1000,"ftol":2e-12,"gtol":5e-8,"maxcor":25,"maxls":35})
    loss,R,t,P,Kcc=prob.calc(res.x,detail=True)
    np.savez(f"/work/bias_{name}.npz",R=R,t=t,P=P,loss=loss,Kcc=Kcc)
    records.append((float(loss),name))
    print(name,"initial",initial,"final",loss,"iterations",res.nit,
          "seconds",round(time.time()-start,1),"status",res.message,flush=True)
    print("bias coordinates",np.round(t,3),"outgoing norms",np.round(np.linalg.norm(P,axis=0),2),flush=True)
best=min(records)
open("/work/best_bias_name.txt","w").write(best[1])
print("best by weight-tensor objective",best)
