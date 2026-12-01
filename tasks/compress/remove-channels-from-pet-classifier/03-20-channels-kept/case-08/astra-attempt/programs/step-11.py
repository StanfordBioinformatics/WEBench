# WHY: Compare two decompositions solely by the same weight-only tensor objective.
import sys,time,numpy as np
from scipy.optimize import minimize
sys.path.insert(0,"/work")
from robust_tensor import RobustTensor
obj=RobustTensor()
bounds=[(None,None)]*2560+[(-1.5,3.0)]*20
best=None
for name,path in [("continued","/work/optimized1.npz"),("greedy","/work/robust_start.npz")]:
    x=np.load(path)["x"]
    counter=[0]; start=time.time()
    def cb(z):
        counter[0]+=1
        if counter[0]%200==0:
            print(name,"iteration",counter[0],"objective",obj.evaluate(z,gradient=False),
                  "seconds",round(time.time()-start,1),flush=True)
    res=minimize(obj.evaluate,x,jac=True,method="L-BFGS-B",bounds=bounds,callback=cb,
                 options={"maxiter":1200,"maxcor":25,"ftol":1e-12,"gtol":8e-8,"maxls":30})
    np.savez("/work/robust_"+name+".npz",x=res.x,fun=res.fun)
    print(name,"finished",res.message,"iterations",res.nit,"objective",res.fun,
          "seconds",round(time.time()-start,1),flush=True)
    if best is None or res.fun<best.fun: best=res
np.savez("/work/robust_best.npz",x=best.x,fun=best.fun)
z=obj.save_candidate(best.x,"/work/answer.npz")
print("selected tensor error",z["loss"],"kernel condition",z["condition"])
print("thresholds",np.round(z["t"],4))
print("filter mixing norms",np.quantile(np.linalg.norm(z["C"],axis=1),[0,.25,.5,.75,1]))
