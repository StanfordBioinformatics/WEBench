# WHY: Refine and select solely by the spatial weight-tensor objective; save the chosen answer.
import sys,time,hashlib,json
sys.path.insert(0,"/work")
import numpy as np
from scipy.optimize import minimize
from spatial_compressor import SpatialCompressor
sc=SpatialCompressor()
bounds=[(None,None)]*2560+[(-1.5,4.)]*20
candidates=["spatial_task_pair","spatial_task_warm","spatial_task_rotate"]
for name in ["multi_00","multi_01","multi_06"]:
    start=time.time()
    x=np.load("/work/opt_"+name+".npy")
    res=minimize(sc.objective,x,jac=True,method="L-BFGS-B",bounds=bounds,
        options={"maxiter":800,"maxcor":30,"ftol":2e-11,"gtol":1e-5,"maxls":30})
    newname="spatial_"+name
    np.save("/work/opt_"+newname+".npy",res.x)
    info=sc.save(res.x,"/work/candidate_"+newname+".npz")
    candidates.append(newname)
    print(newname,"loss",res.fun,"iterations",res.nit,"seconds",time.time()-start,flush=True)
    print("tensor losses",np.round(info[1],4),flush=True)
ranked=sorted((sc.objective(np.load("/work/opt_"+n+".npy"))[0],n) for n in candidates)
loss,name=ranked[0]
x=np.load("/work/opt_"+name+".npy")
info=sc.save(x,"/work/answer.npz")
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
print("ranked spatial weight objectives",ranked)
print("FROZEN ANSWER",name,"relative tensor loss",loss/sc.const,"sha256",digest)
print("selected thresholds",np.round(x[2560:],4))
for key,val in np.load("/work/answer.npz").items():
    print(key,val.shape,val.dtype,"finite",np.isfinite(val).all(),"maximum magnitude",np.abs(val).max())
with open("/work/design_record.json","w") as f:
    json.dump({"chosen":name,"objective":loss,"target_energy":sc.const,
               "relative_weight_tensor_error":loss/sc.const,"sha256":digest,
               "network_passes_used_at_selection":0},f,indent=2)
