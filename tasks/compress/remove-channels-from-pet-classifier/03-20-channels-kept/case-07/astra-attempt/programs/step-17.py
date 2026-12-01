# WHY: Search alternative weight factorizations under the fixed algebraic objective, without behavioral scoring.
import sys,time
sys.path.insert(0,"/work")
from physical_compression import PhysicalTensorCompression
import numpy as np
Z=np.load("/work/analysis_weights.npz"); D=np.load("/work/tensor_design.npz")
S=np.load("/work/physical_design.npz")
model=PhysicalTensorCompression(D["C"],Z["F"],Z["sig"],Z["mu"],S["Cs"],S["weights"],Q=D["Q"])
base=np.load("/work/physical_pairs.npz")["x"]
_,_,basis=np.linalg.svd((Z["F"]*(Z["sig"]*Z["q"]))@model.U,full_matrices=False)
starts=[]
for threshold in (.6,1.5,3.):
    starts.append((f"linear_{threshold}",np.r_[basis[:20].ravel(),np.full(20,threshold)]))
rng=np.random.default_rng(2026)
for j,amplitude in enumerate((.12,.25,.45,.8,.25,.45,.8)):
    Y=base[:2560].reshape(20,128).copy()
    noise=rng.normal(size=Y.shape)
    noise/=np.linalg.norm(noise,axis=1)[:,None]
    Y+=amplitude*noise
    t=base[2560:]+rng.normal(0,.12,20)
    starts.append((f"perturb_{j}",np.r_[Y.ravel(),t]))
results=[]
for name,x in starts:
    start=time.time()
    res=model.optimize(x,maxiter=700)
    a=model.evaluate(res.x,True)
    np.savez(f"/work/search_{name}.npz",x=res.x,**a)
    results.append((a["loss"],name))
    print(name,"loss",round(a["loss"],6),"iterations",res.nit,
          "seconds",round(time.time()-start,2),"threshold range",np.round([a["t"].min(),a["t"].max()],3))
print("Sorted algebraic objectives:",sorted(results))
