# WHY: Finalize the factorization using only the declared weight-tensor objective.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import importlib.util, numpy as np, shutil
from scipy.optimize import minimize
spec=importlib.util.spec_from_file_location("tr","/work/trace_compress.py")
tr=importlib.util.module_from_spec(spec); spec.loader.exec_module(tr)
results=[]
for initial in ["trace_pooled_tensor_16","tensor_0","tensor_1","tensor_4","tensor_9"]:
    x=tr.fromfile("/work/"+initial+".npz")
    r=minimize(tr.calc,x,jac=True,method="L-BFGS-B",
               bounds=[(None,None)]*(tr.k*tr.dim)+[(-.8,3.)]*tr.k,
               options=dict(maxiter=700,ftol=1e-13,gtol=5e-8,maxcor=20,maxls=40))
    name="final_"+initial
    z=tr.save(r.x,name)
    results.append((float(z["loss"]),name,r.nit))
    print(name,"loss",z["loss"],"iterations",r.nit,"threshold range",z["t"].min(),z["t"].max())
best=min(results)
print("Selected by weight-tensor objective:",best)
shutil.copyfile("/work/"+best[1]+".npz","/work/answer.npz")
shutil.copyfile("/work/"+best[1]+"_factor.npz","/work/answer_factor.npz")
open("/work/selected_design.txt","w").write(repr(best)+"\n")
ans=np.load("/work/answer.npz")
z=np.load("/work/answer_factor.npz")
print("Pooled residuals:",z["residual_h"][:64].mean(axis=0))
print("Unpooled residuals:",z["residual_h"][64])
print("Trace residuals:",z["trace_residuals"])
print("Bias correction norm:",np.linalg.norm(ans["fc1_b"]-tr.S["d"]))
print("Thresholds:",z["t"])
for key in ans.files:
    a=ans[key]
    print(key,a.shape,a.dtype,"finite",np.isfinite(a).all(),"maxabs",np.max(np.abs(a)))
