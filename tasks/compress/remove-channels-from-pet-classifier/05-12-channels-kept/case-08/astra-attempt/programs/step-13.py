# WHY: Finalize the weight-only decomposition, map its factors back to convolution weights, and write the required float64 arrays.
import sys,time,numpy as np
from scipy.optimize import minimize
sys.path.insert(0,'/work')
from pooled_factor import PooledFactor
obj=PooledFactor(order=16,ridge=1e-4,local_share=.1)
bounds=[(None,None)]*1536+[(-1.5,3.)]*12
best=None
start=time.time()
for trial in [1,5,4]:
    z=np.load(f'/work/pooled_trial{trial}.npz')['z']
    result=minimize(obj.calc,z,jac=True,method='L-BFGS-B',bounds=bounds,
        options=dict(maxiter=650,ftol=1e-12,gtol=2e-6,maxcor=25,maxls=30))
    det=obj.calc(result.x,details=True)
    print("final initialization",trial,"loss",result.fun,"iterations",result.nit,
          "elapsed",round(time.time()-start,1),flush=True)
    if best is None or result.fun<best[0]:
        best=(result.fun,det,result.x.copy(),trial)
loss,det,z,trial=best
np.savez('/work/final_factor.npz',z=z,trial=trial,**det)
D=np.load('/work/pooled_data.npz')
T,Q,theta=det['T'],det['Q'],det['theta']
conv=(T@D['A'].reshape(128,-1)).reshape(12,128,7,1)
bias=theta+T@(D['bn']-D['alpha'])
fcb=D['fc1_b']+D['V']@D['source_c0']-Q@det['c0']
answer=dict(conv6_w=np.asarray(conv,dtype=np.float64),
            conv6_b=np.asarray(bias,dtype=np.float64),
            fc1_w=np.asarray(Q,dtype=np.float64),
            fc1_b=np.asarray(fcb,dtype=np.float64))
for name,v in answer.items():
    assert np.isfinite(v).all() and np.max(np.abs(v))<=1e6
    print(name,v.shape,v.dtype,"range",float(v.min()),float(v.max()))
np.savez('/work/answer.npz',**answer)
print("final weight-tensor residual",loss,"source norm",obj.const,
      "relative",loss/obj.const)
print("per-order residuals",det['errors'])
print("offsets",theta)
print("source-channel mixing row norms",np.linalg.norm(T,axis=1))
print("No network executions or image/label fitting have been used.")
