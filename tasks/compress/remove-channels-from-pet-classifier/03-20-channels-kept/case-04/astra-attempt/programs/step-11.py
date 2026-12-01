# WHY: Reduce nonconvex tensor-factorization local-minimum risk using additional starts, scored only by the same weight objective.
import sys,time,json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0,"/work")
from tensor_compression import TensorCompression
from robust_tensor_compression import RobustTensorCompression
W=dict(np.load("/work/source_weights.npz"))
setup=np.load("/work/compression_setup.npz")
small=TensorCompression(W,setup["K"],dim=40)
obj=RobustTensorCompression(W,[setup["Kraw"],setup["Kmetric"]],dim=128,degree=24)
bestx=np.load("/work/robust_best_state.npz")["x"]
bestloss=obj.fun(bestx)[0]
bounds=[(None,None)]*2560+[(-.7,3.)]*20
records=[]
for seed in range(3,19):
    xo=small.init(seed,"cluster")
    B,t,_,_=small.unpack(xo)
    x0=obj.from_P(B@small.Pmap,t)
    start=time.time()
    r=minimize(obj.fun,x0,jac=True,method="L-BFGS-B",bounds=bounds,
               options={"maxiter":1000,"ftol":5e-12,"gtol":2e-5,"maxcor":35,"maxls":30})
    value=float(r.fun)
    improved=value<bestloss
    if improved:
        bestloss=value; bestx=r.x.copy()
        np.savez("/work/robust_best_state.npz",x=bestx)
        obj.candidate(bestx,"/work/robust_best_candidate.npz")
    row=dict(seed=seed,loss=value,relative=value/obj.const,iterations=r.nit,
             seconds=time.time()-start,new_best=improved)
    records.append(row)
    print(json.dumps(row))
Path("/work/extra_start_log.json").write_text(json.dumps(records,indent=2))
obj.candidate(bestx,"/work/robust_best_candidate.npz")
print("best fixed-objective loss",bestloss,"relative",bestloss/obj.const)
