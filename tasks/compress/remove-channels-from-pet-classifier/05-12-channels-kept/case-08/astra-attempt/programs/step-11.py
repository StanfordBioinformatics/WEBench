# WHY: Refine the 12-channel factorization against pooled weight tensors, never against examples or network responses.
import sys,time,numpy as np
from scipy.optimize import minimize
sys.path.insert(0,'/work')
from pooled_factor import PooledFactor,X
D=np.load('/work/factor_data.npz')
IXold=np.linalg.inv(D['X'])
obj=PooledFactor(order=8,ridge=1e-4,local_share=.1)
bounds=[(None,None)]*1536+[(-1.5,3.)]*12
start=time.time()
best=(np.inf,None)
for trial in [3,1,0,2,4,5]:
    old=np.load(f'/work/factor_trial{trial}.npz')
    B=old['B']@IXold@X
    norms=np.linalg.norm(B,axis=1)
    B/=norms[:,None]
    z=np.r_[B.ravel(),old['theta']/norms]
    result=minimize(obj.calc,z,jac=True,method='L-BFGS-B',bounds=bounds,
        options=dict(maxiter=800,ftol=1e-11,gtol=3e-6,maxcor=25,maxls=30))
    det=obj.calc(result.x,details=True)
    print("initialization",trial,"loss",result.fun,"iterations",result.nit,
          "status",result.message)
    print("tensor errors",np.round(det['errors'],5),"offsets",np.round(det['theta'],3),
          "elapsed",round(time.time()-start,1),flush=True)
    np.savez(f'/work/pooled_trial{trial}.npz',z=result.x,**det)
    if result.fun<best[0]:
        best=(result.fun,trial)
        np.savez('/work/pooled_best.npz',z=result.x,trial=trial,**det)
print("best",best,"relative tensor residual",best[0]/obj.const)
