# WHY: Optimize only the supplied-weight tensor reconstruction objective; no network evaluations are used.
import numpy as np, time, json, shutil
from scipy.optimize import minimize
ns={}
exec(open("/work/tensor_compress.py").read(),ns)
records=[]
for kind in ["svd","hybrid_11","pairs"]:
    x0=ns["initial"](kind)
    start=time.time()
    print("start",kind,"objective",ns["evaluate"](x0)[0],flush=True)
    result=minimize(ns["evaluate"],x0,jac=True,method="L-BFGS-B",
                    bounds=[(None,None)]*(16*128)+[(-1.5,6.)]*16,
                    options={"maxiter":1600,"ftol":1e-11,"gtol":2e-5,"maxcor":30,"maxls":40})
    np.save("/work/tensor_"+kind+"_params.npy",result.x)
    stats=ns["save_candidate"](result.x,"/work/tensor_"+kind+".npz")
    stats.update(kind=kind,iterations=int(result.nit),evaluations=int(result.nfev),
                 seconds=time.time()-start,status=str(result.message))
    records.append(stats)
    print(json.dumps(stats),flush=True)
best=min(records,key=lambda r:r["loss"])
shutil.copyfile("/work/tensor_"+best["kind"]+".npz","/work/answer.npz")
open("/work/tensor_records.json","w").write(json.dumps(records,indent=2))
print("Selected by weight-tensor objective:",best["kind"])
