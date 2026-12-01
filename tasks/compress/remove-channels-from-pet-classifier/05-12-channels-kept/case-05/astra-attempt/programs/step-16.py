# WHY: Optimize the final two-metric, trace-augmented weight objective; no behavioral scoring.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys,time
sys.path.insert(0,"/work")
import numpy as np
from scipy.optimize import minimize
from trace_opt import TraceBiasProblem
prob=TraceBiasProblem("/work/tensor_problem_robust.npz")
old=np.load("/work/tensor_problem_bn.npz")
basis_change=old["H"]@np.linalg.inv(prob.H)
records=[]
for name in ["12","43","svd"]:
    sol=np.load(f"/work/trace_{name}.npz")
    R=sol["R"]@basis_change
    n=np.linalg.norm(R,axis=1)
    R/=n[:,None]
    t=sol["t"]/n
    z=np.r_[R.ravel(),np.clip(t,-1,4)]
    initial=prob.calc(z)[0]
    start=time.time()
    res=minimize(prob.calc,z,jac=True,method="L-BFGS-B",
                 bounds=[(None,None)]*1536+[(-1.,4.)]*12,
                 options={"maxiter":1200,"ftol":1e-12,"gtol":4e-8,"maxcor":30,"maxls":35})
    loss,R,t,P,Kcc=prob.calc(res.x,detail=True)
    np.savez(f"/work/robust_{name}.npz",R=R,t=t,P=P,loss=loss,Kcc=Kcc)
    records.append((float(loss),name))
    print(name,"initial",initial,"final",loss,"iterations",res.nit,
          "seconds",round(time.time()-start,1),flush=True)
    print("bias coordinates",np.round(t,3),flush=True)
best=min(records)
open("/work/best_robust_name.txt","w").write(best[1])
print("best weight-only objective",best)
