# WHY: Refine the algebraic tensor factorization and choose parameters solely by weight-tensor error.
import numpy as np, time, json, shutil
from scipy.optimize import minimize
from pathlib import Path
code=Path("/work/tensor_compress.py").read_text().replace("degree=6\n","degree=16\n")
Path("/work/tensor_compress16.py").write_text(code)
ns={}
exec(code,ns)
U,H,B,gamma=[ns[n] for n in ["U","H","B","gamma"]]
rng=np.random.default_rng(31016)

def cluster_start(seed):
    rr=np.random.default_rng(seed)
    importance=np.sum(B*(H@B),axis=0)*gamma**2
    centers=[int(rr.choice(128,p=importance/importance.sum()))]
    for _ in range(15):
        dist=np.maximum(0,1-np.max(U@U[centers].T,axis=1))
        score=importance*dist**2
        score[centers]=0
        centers.append(int(rr.choice(128,p=score/score.sum())))
    V=U[centers].copy()
    for _ in range(40):
        labels=np.argmax(U@V.T,axis=1)
        Vnew=V.copy()
        for j in range(16):
            mask=labels==j
            if np.any(mask):
                v=np.sum(U[mask]*importance[mask,None],axis=0)
                Vnew[j]=v/np.linalg.norm(v)
        if np.linalg.norm(Vnew-V)<1e-10:
            break
        V=Vnew
    return np.r_[V.ravel(),np.full(16,0.4)]

starts=[
    ("warm_svd",np.load("/work/tensor_svd_params.npy")),
    ("warm_hybrid",np.load("/work/tensor_hybrid_11_params.npy")),
    ("warm_pairs",np.load("/work/tensor_pairs_params.npy")),
    ("hybrid12",ns["initial"]("hybrid_12")),
    ("hybrid10",ns["initial"]("hybrid_10")),
]
for i in range(6):
    starts.append((f"cluster{i}",cluster_start(500+i)))
warm=starts[0][1]
for i in range(3):
    x=warm.copy()
    x[:2048]+=rng.normal(0,0.025,size=2048)
    x[2048:]=np.clip(x[2048:]+rng.normal(0,.25,size=16),-1.5,6)
    starts.append((f"perturb{i}",x))

records=[]
for kind,x0 in starts:
    st=time.time()
    result=minimize(ns["evaluate"],x0,jac=True,method="L-BFGS-B",
                    bounds=[(None,None)]*2048+[(-1.5,6.)]*16,
                    options={"maxiter":2400,"ftol":2e-12,"gtol":1e-5,"maxcor":35,"maxls":40})
    prefix="/work/high_"+kind
    np.save(prefix+"_params.npy",result.x)
    stats=ns["save_candidate"](result.x,prefix+".npz")
    stats.update(kind=kind,iterations=int(result.nit),seconds=time.time()-st)
    records.append(stats)
    print(kind,"loss",round(stats["loss"],7),"relative",round(stats["relative"],7),
          "iterations",result.nit,"seconds",round(stats["seconds"],2),flush=True)
best=min(records,key=lambda r:r["loss"])
shutil.copyfile("/work/high_"+best["kind"]+".npz","/work/answer.npz")
shutil.copyfile("/work/high_"+best["kind"]+"_params.npy","/work/chosen_params.npy")
Path("/work/high_records.json").write_text(json.dumps(records,indent=2))
print("Selected by weight tensors:",json.dumps(best))
