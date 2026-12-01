# WHY: Match the same weight tensors across variance-scaled analytic metrics, guarding against a fragile Gaussian-scale approximation.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import numpy as np,sys,time
from scipy.optimize import minimize
sys.path.insert(0,"/work")
from ensemble_factor import EnsembleFactor
D=dict(np.load("/work/source_weights.npz"))
names=["pooled_geometry","geometry_rawpool","geometry_globalpool","geometry_local"]
base=[dict(np.load("/work/"+n+".npz")) for n in names]
fractions=[.27,.135,.135,.06]
geometries=list(base)
for gi in [0,2]:
    for scale in [.5,2.0]:
        g={k:np.array(v,copy=True) for k,v in base[gi].items()}
        g["Gs"]=scale*g["Gs"]
        nr=g["Gs"].shape[0]
        g["C"]=np.mean([g["Gs"][r,r] for r in range(nr)],axis=0)+g["edge"]@g["edge"].T/nr
        geometries.append(g)
        fractions.append(.1)
obj=EnsembleFactor(D,geometries,fractions,N=16)
prev=EnsembleFactor(D,base,[.45,.225,.225,.10],N=16)
np.savez("/work/final_objective_spec.npz",fractions=np.array(fractions),N=np.array(16))
print("objective metric weights",np.round(obj.weights,6))
best=None
for run in [1,2,0]:
    old=np.load(f"/work/ensemble_state_{run}.npz")["x"]
    _,T,b,B,bias,_=prev.fg(old,True)
    x=obj.convert(T,b)
    # Evaluate the previously constructed weights in the new tensor metrics.
    fixed=[]
    for m in obj.metrics:
        Kxs,Kss,mean=m.forward(T,b)
        off=D["fc1_b"]+obj.F@m.mean-B@mean-bias
        e=(np.sum(obj.J*m.K)-2*np.sum((obj.F.T@obj.H@B)*Kxs)
           +np.sum((B.T@obj.H@B)*Kss)+off@obj.H@off)
        fixed.append(e/np.sum(obj.J*m.K))
    print("initial fixed-weight residuals",run,np.round(fixed,6))
    start=time.time()
    res=minimize(obj.fg,x,jac=True,method="L-BFGS-B",
                 bounds=[(None,None)]*2048+[(-.75,4)]*16,
                 options={"maxiter":500,"ftol":8e-11,"gtol":1e-7,"maxcor":30})
    val,T,B,b,resids=obj.export(res.x,f"/work/robust_candidate_{run}.npz")
    np.savez(f"/work/robust_state_{run}.npz",x=res.x,objective=val)
    print("run",run,"seconds",round(time.time()-start,2),"iterations",res.nit,
          "robust tensor residual",val,"individual residuals",np.round(resids,6),
          "thresholds",np.round(b,3),"max mixture norm",np.linalg.norm(T,axis=1).max())
    if best is None or val<best[0]:best=(val,res.x.copy(),run)
np.savez("/work/best_robust_state.npz",x=best[1],objective=best[0],run=best[2])
obj.export(best[1],"/work/answer.npz")
print("selected solely by robust weight objective",best[0],best[2])
