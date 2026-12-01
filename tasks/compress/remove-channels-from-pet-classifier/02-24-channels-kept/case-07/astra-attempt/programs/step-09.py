# WHY: Optimize the pooled parameter-tensor objective; selection uses only this weight objective.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys,time,json,shutil
sys.path.insert(0,"/work")
from pooled_compress import *
from scipy.optimize import minimize
shutil.copyfile("/work/answer.npz","/work/pointwise_answer.npz")
starts=[("point_best","/work/best_tensor.npy"),
        ("point_17","/work/opt_cluster17.npy"),
        ("point_103","/work/opt_cluster103.npy"),
        ("spectral","/work/initial_spectral.npy")]
records=[]
for name,path in starts:
    tic=time.time()
    res=minimize(evaluate,np.load(path),jac=True,method="L-BFGS-B",
        bounds=[(None,None)]*(24*DIM)+[(-1.,1.5)]*24,
        options={"maxiter":1400,"maxls":30,"ftol":3e-11,"gtol":3e-6,"maxcor":30})
    np.save(f"/work/pooled_{name}.npy",res.x)
    info=save(res.x,f"/work/pooled_{name}.npz")
    info.update(name=name,iterations=int(res.nit),seconds=round(time.time()-tic,2),
                success=bool(res.success),message=str(res.message))
    print(json.dumps(info),flush=True)
    records.append(info)
best=min(records,key=lambda r:r["loss"])
x=np.load("/work/pooled_"+best["name"]+".npy")
np.save("/work/best_pooled.npy",x)
save(x,"/work/answer.npz")
json.dump(records,open("/work/pooled_records.json","w"),indent=2)
print("Selected by pooled weight objective",best["name"],
      "relative squared tensor error",best["loss"]/CONST)
