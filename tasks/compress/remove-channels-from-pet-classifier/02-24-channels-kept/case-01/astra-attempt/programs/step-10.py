# WHY: Finalize the padding-aware weight-tensor decomposition and validate the four submitted arrays without behavioral fitting.
import numpy as np,sys,json,hashlib,time
from scipy.optimize import minimize
sys.path.insert(0,"/work")
from boundary_tensor import BoundaryTensorObjective
obj=BoundaryTensorObjective(N=12)
bestx=np.load("/work/boundary0_state.npz")["x"].copy()
best=obj.evaluate(bestx,False)[0]
runs=[{"start":"boundary0","loss":float(best)}]
starts=[
    ("alternate_basin",np.load("/work/pooled0_state.npz")["x"]),
    ("local_tensor_start",np.load("/work/tensor0_state.npz")["x"])
]
rng=np.random.default_rng(141)
perturbed=bestx.copy()
perturbed[:-24]+=rng.normal(size=24*128)*.055
starts.append(("weight_perturbation",perturbed))
for name,x in starts:
    result=minimize(obj.evaluate,x,jac=True,method="L-BFGS-B",
        bounds=[(None,None)]*(24*128)+[(-1.,2.5)]*24,
        options={"maxiter":600,"maxcor":25,"ftol":1e-12,"gtol":3e-6,"maxls":35})
    loss=obj.evaluate(result.x,False)[0]
    print(name,"tensor residual",loss,"iterations",result.nit,flush=True)
    runs.append({"start":name,"loss":float(loss),"iterations":int(result.nit)})
    if loss<best:
        best=float(loss); bestx=result.x.copy()
report=obj.write(bestx,"/work/answer.npz")
np.savez("/work/final_tensor_state.npz",x=bestx,N=12)
expected={"conv6_w":(24,128,7,1),"conv6_b":(24,),"fc1_w":(128,24),"fc1_b":(128,)}
with np.load("/work/answer.npz") as a:
    assert set(a.files)==set(expected)
    for key,shape in expected.items():
        assert a[key].shape==shape and a[key].dtype==np.float64
        assert np.isfinite(a[key]).all() and np.max(np.abs(a[key]))<=1e6
        print(key,shape,"maxabs",float(np.max(np.abs(a[key]))))
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
print("final weight-only residual",best,"relative",best/obj.const,"source norm squared",obj.const)
print("sha256",digest)
with open("/work/final_report.json","w") as f:
    json.dump({"runs":runs,"residual":best,"relative_residual":best/obj.const,
               "source_norm_squared":float(obj.const),"sha256":digest,
               "network_evaluations":0,"photograph_accuracy_tested":False},f,indent=2)
