# WHY: Optimize and compare decompositions using only source weight tensors and stored BN parameters.
import sys, time, json
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0,"/work")
from tensor_compression import TensorCompression
W=dict(np.load("/work/source_weights.npz"))
K=np.load("/work/compression_setup.npz")["K"]
obj=TensorCompression(W,K,dim=40,degree=12,readout_weight=.5,ridge=1e-5)
bounds=[(None,None)]*(20*obj.dim)+[(-.7,1.2)]*20
results=[]
start=time.time()
for num,(kind,seed) in enumerate([("cluster",0),("cluster",1),("cluster",2),("signed",0)]):
    x0=obj.init(seed,kind)
    t=time.time()
    res=minimize(obj.fun,x0,jac=True,method="L-BFGS-B",bounds=bounds,
                 options={"maxiter":1200,"ftol":1e-11,"gtol":1e-5,"maxcor":30,"maxls":30})
    loss,B,sh,D,stats=obj.fun(res.x,True)
    path=f"/work/tensor_candidate_{num}.npz"
    obj.candidate(res.x,path)
    np.savez(f"/work/tensor_state_{num}.npz",x=res.x,K=K)
    row={"id":num,"initialization":kind,"seed":seed,"loss":float(loss),
         "relative_loss":float(loss/obj.const),"iterations":res.nit,
         "seconds":time.time()-t,"shift_range":[float(sh.min()),float(np.median(sh)),float(sh.max())],
         **{k:float(v) for k,v in stats.items()}}
    results.append(row)
    print(json.dumps(row))
    print("termination",res.message,"gradient norm",np.linalg.norm(res.jac))
best=min(results,key=lambda r:r["loss"])
np.savez("/work/tensor_best_state.npz",**dict(np.load(f"/work/tensor_state_{best['id']}.npz")))
from pathlib import Path
Path("/work/optimization_log.json").write_text(json.dumps(results,indent=2))
print("best weight-only objective",best["id"],"elapsed",time.time()-start)
