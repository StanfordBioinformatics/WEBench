# WHY: Minimize the refined weight-tensor objective from several parameter-only initializations.
import numpy as np, sys, time
from scipy.optimize import minimize
sys.path.insert(0,'/work')
from tensor_objective_v2 import objective, outgoing, unpack, constant
Z=np.load('/work/tensor_setup_v2.npz')
starts={'warm':np.load('/work/v2_initial.npy')}
_,_,v=np.linalg.svd((Z['Bm']*Z['cs'][0])@Z['N'],full_matrices=False)
rng=np.random.default_rng(8731)
for nlin in [10,14]:
    # High-offset units provide smooth linear directions; remaining directions start from source weights.
    inds=rng.choice(128,28-nlin,replace=False)
    U=np.vstack([v[:nlin],Z['N'][inds]])
    t=np.r_[np.full(nlin,3.),np.full(28-nlin,-.15)]
    starts['linear'+str(nlin)]=np.r_[U.ravel(),t]
for seed in [1,2]:
    warm=starts['warm'].copy()
    warm[:-28]+=np.random.default_rng(seed).normal(0,.015,28*128)
    warm[-28:]+=np.random.default_rng(seed+10).normal(0,.5,28)
    starts['perturbed'+str(seed)]=warm
bounds=[(None,None)]*(28*128)+[(-2.,5.)]*28
scores={}
for name,x0 in starts.items():
    begin=time.time()
    initial=objective(x0,False)
    res=minimize(objective,x0,jac=True,method='L-BFGS-B',bounds=bounds,
                 options={'maxiter':2500,'maxcor':35,'ftol':1e-11,'gtol':1e-6,'maxls':40})
    U,t,_=unpack(res.x); D=outgoing(U,t)
    np.savez('/work/factor_v2_'+name+'.npz',U=U,t=t,D=D,objective=res.fun,x=res.x)
    scores[name]=float(res.fun)
    print(name,'initial',initial,'final',res.fun,'fraction',res.fun/constant,
          'iterations',res.nit,'seconds',time.time()-begin,flush=True)
    print('offsets',np.round(t,3),'fc1 norms',np.round(np.quantile(np.linalg.norm(D,axis=0),[0,.5,1]),3),
          'status',res.message,flush=True)
print('weight-only residuals',scores)
