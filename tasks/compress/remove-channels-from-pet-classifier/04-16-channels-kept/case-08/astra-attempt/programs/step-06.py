# WHY: Optimise and compare algebraic weight-tensor factorizations only.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys,time
sys.path.insert(0,"/work")
import numpy as np
from scipy.optimize import minimize
from tensor_compress import load_factorizer
f=load_factorizer()
bounds=[(None,None)]*(16*f.Q.shape[1])+[(-1.5,3.0)]*16
best=None
for seed,kind in [(0,"cluster"),(1,"cluster"),(2,"cluster"),(3,"linear"),(4,"paired"),(5,"cluster")]:
    start=time.time()
    x=f.initial(seed,kind)
    res=minimize(f.evaluate,x,jac=True,method="L-BFGS-B",bounds=bounds,
                 options=dict(maxiter=1600,ftol=2e-11,gtol=2e-6,maxcor=15,maxls=30))
    loss,V,t,C,r=f.components(res.x)
    np.savez(f"/work/factor_{seed}.npz",x=res.x,loss=np.array(loss),residuals=r)
    print("run",seed,kind,"loss",round(loss,6),"iterations",res.nit,"seconds",round(time.time()-start,2),
          "status",res.message)
    print("residual fractions by degree",np.round(r/f.constants,4))
    print("shifts",np.round(np.sort(t),3),"readout norm",round(np.linalg.norm(C),3))
    if best is None or loss<best[0]:
        best=(loss,res.x.copy(),seed)
        np.savez("/work/best_factor.npz",x=res.x,loss=np.array(loss),seed=np.array(seed))
        np.savez("/work/tensor_candidate.npz",**f.arrays(res.x))
print("BEST",best[0],best[2])
