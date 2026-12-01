# WHY: Select a factorization solely by the predetermined weight-space objective.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys,time
sys.path.insert(0,"/work")
import numpy as np
from scipy.optimize import minimize
from refined_factor import load_refined
from tensor_compress import load_factorizer
f=load_refined()
bounds=[(None,None)]*(16*f.Q.shape[1])+[(-1.5,6.0)]*16
old=load_factorizer()
ox=np.load("/work/best_factor.npz")["x"]
_,Vo,to,_,_=old.components(ox)
R=np.linalg.solve((old.Q*old.gamma[:,None]).T,Vo.T).T
Vn=R@(f.Q*f.gamma[:,None])
ns=np.linalg.norm(Vn,axis=1)
converted=np.concatenate([(Vn/ns[:,None]).ravel(),to/ns])
best=(np.inf,None,None)
records=[]
for seed in range(24):
    kind=("cluster" if seed%6<4 else "linear" if seed%6==4 else "paired")
    x=converted.copy() if seed==0 else f.initial(seed+100,kind)
    start=time.time()
    opt=minimize(f.evaluate,x,jac=True,method="L-BFGS-B",bounds=bounds,
                 options=dict(maxiter=1800,ftol=2e-11,gtol=2e-6,maxcor=20,maxls=30))
    loss,V,t,C,r=f.components(opt.x)
    records.append([seed,loss,opt.nit,time.time()-start])
    if loss<best[0]:
        best=(loss,opt.x.copy(),seed)
        np.savez("/work/refined_best.npz",x=opt.x,loss=np.array(loss),seed=np.array(seed),residuals=r)
        np.savez("/work/refined_candidate.npz",**f.arrays(opt.x))
    print("run",seed,"init",("previous" if seed==0 else kind),"loss",round(loss,7),
          "iterations",opt.nit,"seconds",round(time.time()-start,2))
np.save("/work/refined_runs.npy",np.asarray(records))
loss,V,t,C,r=f.components(best[1])
print("BEST",best[2],loss,"fraction",loss/f.constant)
print("shifts",np.round(np.sort(t),4))
print("degree-wise residual fractions",np.round(r/f.constants,4))
print("readout norm",np.linalg.norm(C))
