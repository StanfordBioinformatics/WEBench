# WHY: Check polynomial-order convergence, refine the final weight-only factorization, and validate the exported tensor schema numerically.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys,time,hashlib
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0,"/work")
from ensemble_factor import EnsembleFactor
D=dict(np.load("/work/source_weights.npz"))
names=["pooled_geometry","geometry_rawpool","geometry_globalpool","geometry_local"]
base=[dict(np.load("/work/"+n+".npz")) for n in names]
geometries=list(base)
fractions=[.27,.135,.135,.06]
for gi in [0,2]:
    for scale in [.5,2.0]:
        g={k:np.array(v,copy=True) for k,v in base[gi].items()}
        g["Gs"]=scale*g["Gs"]
        nr=g["Gs"].shape[0]
        g["C"]=np.mean([g["Gs"][r,r] for r in range(nr)],axis=0)+g["edge"]@g["edge"].T/nr
        geometries.append(g);fractions.append(.1)
oldobj=EnsembleFactor(D,geometries,fractions,N=16)
obj=EnsembleFactor(D,geometries,fractions,N=32)
best=None
for run in [1,2]:
    old=np.load(f"/work/robust_state_{run}.npz")["x"]
    _,T,b,*_=oldobj.fg(old,True)
    x=obj.convert(T,b)
    start=time.time()
    res=minimize(obj.fg,x,jac=True,method="L-BFGS-B",
                 bounds=[(None,None)]*2048+[(-.75,4)]*16,
                 options={"maxiter":350,"ftol":3e-11,"gtol":7e-8,"maxcor":30})
    val,T,B,b,resids=obj.export(res.x,f"/work/final_candidate_{run}.npz")
    np.savez(f"/work/final_state_{run}.npz",x=res.x,objective=val)
    print("run",run,"seconds",round(time.time()-start,2),"iterations",res.nit,
          "order-32 residual",val,"metric residuals",np.round(resids,6))
    if best is None or val<best[0]:best=(val,res.x.copy(),run)
val,T,B,b,resids=obj.export(best[1],"/work/answer.npz")
np.savez("/work/final_design_state.npz",x=best[1],T=T,b=b,
         objective=val,metric_residuals=resids,run=best[2],fractions=fractions,N=32)
expected={"conv6_w":(16,128,7,1),"conv6_b":(16,),"fc1_w":(128,16),"fc1_b":(128,)}
A=np.load("/work/answer.npz")
assert set(A.files)==set(expected)
for k,shape in expected.items():
    v=A[k]
    assert v.shape==shape and v.dtype==np.float64 and np.all(np.isfinite(v)) and np.max(np.abs(v))<=1e6
    print(k,v.shape,v.dtype,"maximum absolute entry",float(np.abs(v).max()))
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
open("/work/frozen_answer.sha256","w").write(digest+"\n")
print("final weight-only selection",best[2],"residual",val)
print("frozen answer SHA256",digest)
