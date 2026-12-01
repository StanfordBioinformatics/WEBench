# WHY: Find a low-residual coupled weight-tensor factorization under the fixed blended metric.
from pathlib import Path
p=Path("/work/tensor_compress.py")
text=p.read_text()
text=text.replace('def __init__(self, pooling=True, degree=8, ridge=1e-6):',
                  'def __init__(self, pooling=True, degree=8, ridge=1e-6, setup="/work/tensor_setup.npz"):')
text=text.replace('z=np.load("/work/tensor_setup.npz")','z=np.load(setup)')
p.write_text(text)
import sys, numpy as np, time
sys.path.insert(0,"/work")
from tensor_compress import TensorDecomposition
from scipy.optimize import minimize
obj=TensorDecomposition(setup="/work/tensor_setup_blended.npz")
rng=np.random.default_rng(202607)
def initialize(kind,seed):
    rr=np.random.default_rng(seed)
    if kind in ["mixed","linear","paired"]:
        return obj.initial(kind,seed)
    if kind=="rotated":
        Q=np.linalg.qr(rr.normal(size=(16,16)))[0]
        return np.r_[(Q@obj.lv[:16]).ravel(),np.full(16,1.4)]
    # Spherical clustering of the original filter-weight directions.
    weights=np.linalg.norm(obj.E,axis=0)
    chosen=[int(rr.choice(128,p=weights/weights.sum()))]
    for _ in range(15):
        distance=np.maximum(0,1-(obj.U@obj.U[chosen].T).max(1))
        probs=weights*distance*distance
        probs[chosen]=0
        chosen.append(int(rr.choice(128,p=probs/probs.sum())))
    V=obj.U[chosen].copy()
    for _ in range(30):
        groups=np.argmax(obj.U@V.T,axis=1)
        for j in range(16):
            ix=groups==j
            if np.any(ix):
                v=(obj.U[ix]*weights[ix,None]).sum(0)
                V[j]=v/np.linalg.norm(v)
    return np.r_[V.ravel(),np.full(16,-.05)]
jobs=[("mixed",i) for i in range(4)]+[("rotated",i) for i in range(8)]+[
      ("cluster",i) for i in range(8)]+[("linear",i) for i in range(2)]+[("paired",0)]
records=[]
start=time.time()
for j,(kind,seed) in enumerate(jobs):
    x0=initialize(kind,seed)
    res=minimize(obj.calc,x0,jac=True,method="L-BFGS-B",
                 bounds=[(None,None)]*2048+[(-2.5,5.)]*16,
                 options=dict(maxiter=1600,ftol=5e-13,gtol=1e-7,maxcor=30))
    tag=f"blend_{kind}{seed}"
    dd=obj.save(res.x,f"/work/{tag}.npz")
    np.save(f"/work/{tag}_params.npy",res.x)
    records.append((float(dd["loss"]),tag,int(res.nit)))
    print(tag,"weight-tensor residual",round(float(dd["loss"]),9),"iterations",res.nit,
          "threshold range",np.round([dd["t"].min(),dd["t"].max()],3),flush=True)
records.sort()
print("Best weight decompositions:",records[:8])
best=records[0][1]
np.savez("/work/blend_selection.npz",best=np.array(best),
         names=np.array([x[1] for x in records]),losses=np.array([x[0] for x in records]))
print("Elapsed seconds",time.time()-start)
