# WHY: Optimise shared compressed weights against the fixed consensus weight-tensor objective.
import sys,time,numpy as np
from scipy.optimize import minimize
sys.path.insert(0,"/work")
from consensus_tensor import ConsensusTensor
obj=ConsensusTensor()
bounds=[(None,None)]*2560+[(-1.5,6.0)]*20
best=None
for name,path in [("continued","/work/robust_best.npz"),("greedy","/work/consensus_start.npz")]:
    x=np.load(path)["x"]; start=time.time(); count=[0]
    def cb(z):
        count[0]+=1
        if count[0]%200==0:
            print(name,"iteration",count[0],"error",obj.evaluate(z,gradient=False),
                  "seconds",round(time.time()-start,1),flush=True)
    res=minimize(obj.evaluate,x,jac=True,method="L-BFGS-B",bounds=bounds,callback=cb,
                 options={"maxiter":1100,"maxcor":30,"ftol":1e-12,"gtol":8e-8,"maxls":30})
    np.savez("/work/consensus_"+name+".npz",x=res.x,fun=res.fun)
    print(name,res.message,"iterations",res.nit,"error",res.fun,"seconds",round(time.time()-start,1),flush=True)
    if best is None or res.fun<best.fun: best=res
np.savez("/work/consensus_best.npz",x=best.x,fun=best.fun)
z=obj.save_candidate(best.x,"/work/answer.npz")
print("selected relative tensor error",z["loss"],"condition",z["condition"])
print("thresholds",np.round(z["t"],4))
print("mixing norms",np.quantile(np.linalg.norm(z["C"],axis=1),[0,.25,.5,.75,1]))
for name,a in np.load("/work/answer.npz").items():
    print(name,a.shape,a.dtype,"maxabs",np.max(np.abs(a)))
