# WHY: Choose the final candidate solely by a fixed weight-tensor objective across multiple initializations.
import sys,time,numpy as np
sys.path.insert(0,"/work")
from robust_compression import RobustCompression
from scipy.optimize import minimize
obj=RobustCompression(P=24,ridge=2e-4)
bounds=[(None,None)]*(28*128)+[(-1,1.5)]*28
starts=[("previous",np.load("/work/tensor_p24_params.npy"))]
starts += [(f"seed{i}",obj.initial(i)) for i in range(20)]
best=None
records=[]
start=time.time()
for name,x in starts:
    result=minimize(obj.evaluate,x,jac=True,method="L-BFGS-B",bounds=bounds,
                    options={"maxiter":1600,"ftol":1e-11,"gtol":1e-6,"maxls":30,"maxcor":20})
    r=obj.evaluate(result.x,True)
    records.append((name,float(r["value"]),int(result.nit)))
    print(name,"objective",round(r["value"],6),"iterations",result.nit)
    if best is None or r["value"]<best[0]:
        best=(r["value"],name,result.x.copy())
        np.save("/work/final_params.npy",result.x)
        obj.save(result.x,"/work/answer.npz")
r=obj.evaluate(best[2],True)
print("selected",best[:2],"seconds",round(time.time()-start,2))
print("tensor error ratios",r["relative"])
print("mean-tensor residual",r["meanerr"],"outgoing norm",r["normB"],
      "threshold quantiles",np.quantile(r["t"],[0,.1,.5,.9,1]))
np.savez("/work/final_weight_diagnostics.npz",
         objective=r["value"],errors=r["errors"],constants=r["const"],
         mean_error=r["meanerr"])
import hashlib,json
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
open("/work/frozen_answer_sha256.txt","w").write(digest)
open("/work/selection_log.json","w").write(json.dumps(records))
print("Frozen answer SHA256:",digest)
