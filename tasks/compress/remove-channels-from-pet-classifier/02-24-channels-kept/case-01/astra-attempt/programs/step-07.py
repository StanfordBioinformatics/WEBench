# WHY: Reduce local-minimum risk in the fixed weight-tensor decomposition; selection uses only its tensor residual.
import os,sys,time,json
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0,"/work")
from tensor_factor import U,CS,spherical_init
from pooled_tensor import PooledTensorObjective
ob=PooledTensorObjective(N=12)
starts=[("previous",np.load("/work/pooled0_state.npz")["x"])]
for seed in range(1,13):
    starts.append((f"cluster{seed}",spherical_init(seed,joint=(seed%2==0))))
# Spectral starts use only the leading directions of the composed first-order weight tensor.
_,_,V=np.linalg.svd(CS@U,full_matrices=False)
starts.append(("paired_spectral",np.r_[np.concatenate([V[:12],-V[:12]],axis=0).ravel(),np.full(24,-.1)]))
starts.append(("spectral",np.r_[V[:24].ravel(),np.full(24,.7)]))
best=np.inf; bestx=None; reports=[]
t0=time.time()
bounds=[(None,None)]*(24*128)+[(-1.,2.5)]*24
for name,x in starts:
    result=minimize(ob.evaluate,x,jac=True,method="L-BFGS-B",bounds=bounds,
                    options={"maxiter":650,"maxcor":25,"ftol":2e-12,"gtol":3e-6,"maxls":35})
    loss=ob.evaluate(result.x,False)[0]
    reports.append({"start":name,"loss":float(loss),"iterations":int(result.nit)})
    print(name,"loss",round(loss,8),"iterations",result.nit,flush=True)
    if loss<best:
        best=loss; bestx=result.x.copy()
        np.savez("/work/best_tensor_state.npz",x=bestx,N=12)
        ob.write(bestx,"/work/best_tensor.npz")
# A few deterministic perturbations of the best weight factorization.
rng=np.random.default_rng(800)
for run in range(4):
    x=bestx.copy()
    x[:24*128]+=rng.normal(size=24*128)*(.035 if run%2==0 else .07)
    result=minimize(ob.evaluate,x,jac=True,method="L-BFGS-B",bounds=bounds,
                    options={"maxiter":650,"maxcor":25,"ftol":2e-12,"gtol":3e-6,"maxls":35})
    loss=ob.evaluate(result.x,False)[0]
    reports.append({"start":f"perturb{run}","loss":float(loss),"iterations":int(result.nit)})
    print("perturb",run,"loss",round(loss,8),"iterations",result.nit,flush=True)
    if loss<best:
        best=loss; bestx=result.x.copy()
        np.savez("/work/best_tensor_state.npz",x=bestx,N=12)
        ob.write(bestx,"/work/best_tensor.npz")
report=ob.write(bestx,"/work/answer.npz")
print("source tensor squared norm",ob.const,"best residual",best,"relative",best/ob.const)
print("elapsed",time.time()-t0)
print("best",report)
with open("/work/tensor_optimization_report.json","w") as f:
    json.dump({"runs":reports,"source_tensor_norm_squared":float(ob.const),
               "best_loss":float(best),"criterion":{"degrees":12,"output_metric":.5,
               "metric_weights":[.35,.65],"pool_fraction":.75,"ridge":1e-6}},f,indent=2)
