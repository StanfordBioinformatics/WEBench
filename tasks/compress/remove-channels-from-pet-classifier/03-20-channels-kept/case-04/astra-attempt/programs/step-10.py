# WHY: Find the best 20-channel decomposition under the fixed multi-metric weight-tensor criterion.
import sys,time,json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0,"/work")
from tensor_compression import TensorCompression
from robust_tensor_compression import RobustTensorCompression
W=dict(np.load("/work/source_weights.npz"))
setup=np.load("/work/compression_setup.npz")
old=TensorCompression(W,setup["K"],dim=40)
obj=RobustTensorCompression(W,[setup["Kraw"],setup["Kmetric"]],dim=128,degree=24)
bounds=[(None,None)]*2560+[(-.7,3.)]*20
records=[]
for i in range(4):
    xo=np.load(f"/work/tensor_state_{i}.npz")["x"]
    _,B,t,_,_=old.fun(xo,True)
    x0=obj.from_P(B@old.Pmap,t)
    begin=time.time()
    r=minimize(obj.fun,x0,jac=True,method="L-BFGS-B",bounds=bounds,
               options={"maxiter":1500,"ftol":2e-12,"gtol":1e-5,"maxcor":40,"maxls":30})
    loss,P,t,D,m,stats=obj.fun(r.x,True)
    obj.candidate(r.x,f"/work/robust_candidate_{i}.npz")
    np.savez(f"/work/robust_state_{i}.npz",x=r.x)
    row=dict(id=i,loss=float(loss),relative_loss=float(loss/obj.const),iterations=r.nit,
             seconds=time.time()-begin,shift_quantiles=np.quantile(t,[0,.25,.5,.75,1]).tolist(),
             **{k:float(v) for k,v in stats.items()})
    records.append(row)
    print(json.dumps(row))
    print("termination",r.message)
best=min(records,key=lambda r:r["loss"])
np.savez("/work/robust_best_state.npz",**dict(np.load(f"/work/robust_state_{best['id']}.npz")))
Path("/work/robust_optimization_log.json").write_text(json.dumps(records,indent=2))
print("best by fixed weight objective",best["id"])
