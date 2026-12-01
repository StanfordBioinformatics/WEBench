# WHY: Refine the prescribed weight-only objective and reduce initialization dependence.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys,time
sys.path.insert(0,"/work")
import numpy as np
from scipy.optimize import minimize
from robust_design import RobustProblem
p=RobustProblem(degree=12)
rng=np.random.default_rng(6028)
base=np.load("/work/opt_robust_greedy_shift.npz")["x"]
starts=[("refine_greedy",base),
        ("refine_pair",np.load("/work/opt_robust_pair_shift.npz")["x"])]
for name in ("cluster_fixed","pair_fixed"):
    a=np.load("/work/opt_"+name+".npz")
    starts.append((name,np.r_[a["x"],np.full(28,float(a["t0"]))]))
for j,scale in enumerate((.04,.10,.20)):
    x=base.copy()
    Z=x[:3584].reshape(28,128)
    Z/=np.linalg.norm(Z,axis=1)[:,None]
    Z+=rng.normal(size=Z.shape)*scale/np.sqrt(128)
    x[-28:]+=rng.normal(size=28)*scale/2
    starts.append(("perturb_"+str(j),x))
records=[]
for name,x in starts:
    start=time.time()
    initial=p.evaluate(x,gradient=False)
    result=minimize(lambda z:p.evaluate(z),x,jac=True,method="L-BFGS-B",
                    bounds=[(None,None)]*3584+[(-1.5,1.5)]*28,
                    options={"maxiter":450,"ftol":8e-11,"gtol":2e-7,"maxcor":25})
    np.savez("/work/finalopt_"+name+".npz",x=result.x,loss=result.fun,iterations=result.nit)
    p.save_candidate("/work/final_"+name+".npz",result.x)
    records.append((result.fun,name))
    print(name,initial,"->",result.fun,"iterations",result.nit,
          "seconds",round(time.time()-start,1),flush=True)
records.sort()
print("weight-objective ranking",records)
best=records[0][1]
x=np.load("/work/finalopt_"+best+".npz")["x"]
p.save_candidate("/work/answer.npz",x)
np.savez("/work/chosen_design.npz",x=x,loss=records[0][0],name=np.array(best))
print("Updated answer from",best)
