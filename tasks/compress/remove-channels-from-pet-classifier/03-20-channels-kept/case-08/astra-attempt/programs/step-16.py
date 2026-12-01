# WHY: Produce the final candidate using the fixed, sensitivity-weighted tensor objective.
from pathlib import Path
Path("/work/final_tensor.py").write_text('''
import numpy as np
from consensus_tensor import ConsensusTensor
class FinalTensor(ConsensusTensor):
    def __init__(self):
        super().__init__(degree=12)
        self.metric=np.load("/work/sensitive_metric.npz")["M"]
        self.H=self.Ab.T@self.metric@self.Ab
        self.total=np.sum(self.H*self.Ktt)
''')
import sys,time,numpy as np
from scipy.optimize import minimize
sys.path.insert(0,"/work")
from final_tensor import FinalTensor
obj=FinalTensor()
bounds=[(None,None)]*2560+[(-1.5,8.0)]*20
best=None
for name,path in [("continued","/work/consensus_best.npz"),("alternate","/work/consensus_greedy.npz")]:
    start=time.time()
    x=np.load(path)["x"]
    print(name,"initial objective",obj.evaluate(x,gradient=False),flush=True)
    res=minimize(obj.evaluate,x,jac=True,method="L-BFGS-B",bounds=bounds,
                 options={"maxiter":1000,"maxcor":30,"ftol":1e-12,"gtol":8e-8,"maxls":30})
    np.savez("/work/final_"+name+".npz",x=res.x,fun=res.fun)
    print(name,res.message,"iterations",res.nit,"objective",res.fun,
          "seconds",round(time.time()-start,1),flush=True)
    if best is None or res.fun<best.fun: best=res
np.savez("/work/final_parameters.npz",x=best.x,fun=best.fun)
z=obj.save_candidate(best.x,"/work/answer.npz")
print("FINAL relative weight-tensor objective",z["loss"],"kernel condition",z["condition"])
print("thresholds",np.round(z["t"],4))
arrays=np.load("/work/answer.npz")
for name in arrays.files:
    a=arrays[name]
    print(name,a.shape,str(a.dtype),"finite",bool(np.isfinite(a).all()),"maxabs",float(np.max(np.abs(a))))
