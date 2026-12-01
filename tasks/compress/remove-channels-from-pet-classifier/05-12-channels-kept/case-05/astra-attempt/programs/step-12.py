# WHY: Refine the fixed weight-space metric using supplied BN scales and fc2 weights, then factor it.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys,time
sys.path.insert(0,"/work")
import numpy as np
from scipy.optimize import minimize
old=np.load("/work/tensor_problem.npz")
D=np.load("/work/folded.npz")
out=np.load("/work/deeper_metric.npz")
gamma=np.asarray(W["bn6_gamma"],dtype=np.float64)
data={k:old[k] for k in old.files}
data["H"]=old["H"]*(old["norm"]/gamma)[None,:]
data["norm"]=gamma
data["Target"]=(out["sqrtout"]@D["A"])*gamma[None,:]
data["outscale"]=np.ones(128)
data["invout"]=out["invout"]
np.savez("/work/tensor_problem_bn.npz",**data)
code=open("/work/bias_opt.py").read()
code=code.replace("def __init__(self):","def __init__(self,path=\"/work/tensor_problem.npz\"):")
code=code.replace('d=np.load("/work/tensor_problem.npz")','d=np.load(path)')
code=code.replace(
    "if detail:return loss,R,t,P/self.outscale[:,None],Kcc",
    'if detail:\n            decoded=self.invout@P if hasattr(self,"invout") else P/self.outscale[:,None]\n            return loss,R,t,decoded,Kcc')
open("/work/bias_opt.py","w").write(code)
from bias_opt import BiasProblem
prob=BiasProblem("/work/tensor_problem_bn.npz")
records=[]
for name in ["12","43","207","svd"]:
    sol=np.load(f"/work/bias_{name}.npz")
    z=np.r_[sol["R"].ravel(),sol["t"]]
    start=time.time()
    initial=prob.calc(z)[0]
    res=minimize(prob.calc,z,jac=True,method="L-BFGS-B",
                 bounds=[(None,None)]*1536+[(-1.,4.)]*12,
                 options={"maxiter":1000,"ftol":2e-12,"gtol":5e-8,"maxcor":25,"maxls":35})
    loss,R,t,P,Kcc=prob.calc(res.x,detail=True)
    np.savez(f"/work/bn_{name}.npz",R=R,t=t,P=P,loss=loss,Kcc=Kcc)
    records.append((float(loss),name))
    print(name,"initial",initial,"final",loss,"iterations",res.nit,
          "seconds",round(time.time()-start,1),flush=True)
    print("bias coordinates",np.round(t,3),flush=True)
best=min(records)
open("/work/best_bn_name.txt","w").write(best[1])
print("best by revised weight-tensor objective",best)
