# WHY: Optimise a decomposition of weight-derived tensors, not a mismatch on network examples.
import sys,time,numpy as np
from scipy.optimize import minimize
sys.path.insert(0,"/work")
from tensor_factor import TensorFactor
obj=TensorFactor()
x=np.load("/work/start.npz")["x"]
start=time.time(); counter=[0]
def callback(z):
    counter[0]+=1
    if counter[0]%100==0:
        f=obj.evaluate(z,gradient=False)
        print("iteration",counter[0],"relative tensor error",f,"seconds",round(time.time()-start,1),flush=True)
        np.savez("/work/optim_checkpoint.npz",x=z)
bounds=[(None,None)]*2560+[(-1.5,3.0)]*20
res=minimize(obj.evaluate,x,jac=True,method="L-BFGS-B",bounds=bounds,
             callback=callback,
             options={"maxiter":900,"maxcor":25,"ftol":2e-12,"gtol":1e-7,"maxls":30})
np.savez("/work/optimized1.npz",x=res.x,fun=res.fun)
z=obj.save_candidate(res.x,"/work/answer.npz")
print("finished",res.message,"iterations",res.nit,"calls",res.nfev,"seconds",time.time()-start)
print("relative tensor error",z["loss"],"kernel condition",z["condition"])
print("thresholds",np.round(z["t"],4))
print("mixing coefficient norm quantiles",np.quantile(np.linalg.norm(z["C"],axis=1),[0,.25,.5,.75,1]))
print("fc1 coefficient norms",np.quantile(np.linalg.norm(z["B"],axis=0),[0,.25,.5,.75,1]))
