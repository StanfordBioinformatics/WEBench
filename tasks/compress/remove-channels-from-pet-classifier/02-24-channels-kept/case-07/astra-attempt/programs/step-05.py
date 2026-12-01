# WHY: Optimize only parameter-tensor reconstruction, using multiple weight-derived starts.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys,time,json
sys.path.insert(0,"/work")
from tensor_compress import *
from scipy.optimize import minimize
from scipy.linalg import svd
def cluster_start(seed):
    rng=np.random.default_rng(seed)
    un=U/np.linalg.norm(U,axis=1,keepdims=True)
    imp=np.linalg.norm(FT,axis=0)*S["bn6_gamma"]
    centers=[int(rng.choice(128,p=imp/imp.sum()))]
    for j in range(1,24):
        ds=np.maximum(1-np.max(un@un[centers].T,axis=1),0)
        prob=imp*ds**2
        centers.append(int(rng.choice(128,p=prob/prob.sum())))
    z=un[centers].copy()
    for _ in range(80):
        lab=np.argmax(un@z.T,axis=1)
        nz=z.copy()
        for j in range(24):
            take=lab==j
            if take.any():
                nz[j]=np.sum(un[take]*imp[take,None],axis=0)
                nz[j]/=np.linalg.norm(nz[j])
        if np.linalg.norm(nz-z)<1e-8:break
        z=nz
    return np.r_[z.ravel(),np.full(24,-.2)]
starts=[("spectral",np.load("/work/initial_spectral.npy"))]
starts += [(f"cluster{s}",cluster_start(s)) for s in [17,37,61,103]]
records=[]
for name,x in starts:
    tic=time.time()
    res=minimize(objective,x,jac=True,method="L-BFGS-B",
        bounds=[(None,None)]*(24*DIM)+[(-1.,1.5)]*24,
        options={"maxiter":1800,"maxls":35,"ftol":2e-11,"gtol":2e-6,"maxcor":30})
    np.save(f"/work/opt_{name}.npy",res.x)
    info=save_candidate(res.x,f"/work/candidate_{name}.npz")
    info.update(name=name,iterations=int(res.nit),seconds=round(time.time()-tic,2),
                success=bool(res.success),message=str(res.message))
    records.append(info)
    print(json.dumps(info),flush=True)
best=min(records,key=lambda r:r["loss"])
x=np.load("/work/opt_"+best["name"]+".npy")
np.save("/work/best_tensor.npy",x)
save_candidate(x,"/work/answer.npz")
json.dump(records,open("/work/optimization_records.json","w"),indent=2)
print("Selected by weight objective:",best["name"])
