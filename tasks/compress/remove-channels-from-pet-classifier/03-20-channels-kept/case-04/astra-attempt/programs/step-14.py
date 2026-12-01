# WHY: Optimize the final fixed scale-robust weight-tensor criterion, with no behavior-based scoring.
import sys,time,json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0,"/work")
from tensor_compression import TensorCompression
from robust_tensor_compression import RobustTensorCompression
from scale_robust_compression import setup_scale_objective
W=dict(np.load("/work/source_weights.npz")); setup=np.load("/work/compression_setup.npz")
obj=setup_scale_objective(W,setup)
old=RobustTensorCompression(W,[setup["Kraw"],setup["Kmetric"]])
small=TensorCompression(W,setup["K"],dim=40)
starts=[("best",np.load("/work/scale_initial.npz")["x"])]
for i in range(4):
    xo=np.load(f"/work/robust_state_{i}.npz")["x"]
    _,P,t,_,_,_=old.fun(xo,True)
    starts.append((f"robust{i}",obj.from_P(P,t)))
for seed in [19,20,21,22,23,24]:
    xo=small.init(seed,"cluster")
    B,t,_,_=small.unpack(xo)
    starts.append((f"cluster{seed}",obj.from_P(B@small.Pmap,t)))
bounds=[(None,None)]*2560+[(-.7,3.)]*20
best=None; records=[]
for label,x0 in starts:
    begin=time.time()
    r=minimize(obj.fun,x0,jac=True,method="L-BFGS-B",bounds=bounds,
               options={"maxiter":1200,"ftol":3e-12,"gtol":1e-5,"maxcor":35,"maxls":30})
    loss,P,t,D,m,stats=obj.fun(r.x,True)
    if best is None or loss<best[0]:
        best=(float(loss),r.x.copy(),label)
        np.savez("/work/scale_best_state.npz",x=r.x)
        obj.candidate(r.x,"/work/scale_best_candidate.npz")
    row=dict(start=label,loss=float(loss),relative=float(loss/obj.const),
             iterations=int(r.nit),seconds=time.time()-begin)
    records.append(row); print(json.dumps(row))
Path("/work/scale_optimization_log.json").write_text(json.dumps(records,indent=2))
loss,P,t,D,m,stats=obj.fun(best[1],True)
print("selected",best[2],"loss",best[0],"relative",best[0]/obj.const)
print("shifts",np.round(t,4))
print("conditioning",stats)
A=np.load("/work/scale_best_candidate.npz")
print("fc1 bias correction norm",np.linalg.norm(A["fc1_b"]-W["fc1_b"]))
