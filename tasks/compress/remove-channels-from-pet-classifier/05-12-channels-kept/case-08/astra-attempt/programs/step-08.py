# WHY: Optimize only the weight-derived tensor decomposition, with multiple initializations to reduce local-minimum sensitivity.
import sys,time
import numpy as np
from scipy.optimize import minimize
from scipy.cluster.vq import kmeans2
sys.path.insert(0,'/work')
from factorize import Factor,X,F
obj=Factor(order=8,ridge=1e-4)
Z=np.c_[X,F.T/np.linalg.norm(F.T,axis=1,keepdims=True)]/np.sqrt(2)
best=None
bounds=[(None,None)]*1536+[(-1.5,3.)]*12
starttime=time.time()
for trial,seed in enumerate([17,3,29,71,109,211]):
    if trial==0:
        z=np.load('/work/factor_initial.npy')
    else:
        _,lab=kmeans2(Z,12,iter=100,minit='++',seed=seed)
        B=np.stack([X[lab==j].mean(axis=0) for j in range(12)])
        B/=np.linalg.norm(B,axis=1,keepdims=True)
        z=np.r_[B.ravel(),np.full(12,[.3,.6,1.][trial%3])]
    result=minimize(obj.calc,z,jac=True,method='L-BFGS-B',bounds=bounds,
                    options=dict(maxiter=900,ftol=1e-11,gtol=2e-6,maxcor=25,maxls=35))
    det=obj.calc(result.x,details=True)
    print("trial",trial,"seed",seed,"loss",result.fun,"iterations",result.nit,
          "status",result.message)
    print("tensor residuals",np.round(det['errors'],5),
          "offsets",np.round(det['theta'],3),
          "max fc1 column norm",np.linalg.norm(det['Q'],axis=0).max(),
          "elapsed",round(time.time()-starttime,1),flush=True)
    np.savez(f'/work/factor_trial{trial}.npz',z=result.x,**det)
    if best is None or result.fun<best[0]:
        best=(result.fun,result.x.copy(),trial)
        np.savez('/work/factor_best.npz',z=result.x,trial=trial,**det)
print("best trial",best[2],"relative tensor residual",best[0]/obj.const)
