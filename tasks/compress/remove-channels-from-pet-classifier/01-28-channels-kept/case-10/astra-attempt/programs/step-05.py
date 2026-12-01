# WHY: Compress parameter tensors by numerical factorization; candidates are scored only by weight-derived tensor residuals.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import numpy as np, sys, time
from scipy.optimize import minimize
from scipy.linalg import solve
sys.path.insert(0,'/work')
from tensor_objective import objective, outgoing, kernels
Z=np.load('/work/tensor_setup.npz')
N=Z['N']; Bm=Z['Bm']; cs=Z['cs']; ct=Z['ct']
k=28
_,_,v=np.linalg.svd((Bm*cs[0])@N,full_matrices=False)
starts={'pairs':np.concatenate([v[:14],-v[:14]],axis=0)}
# Greedy column selection in the same parameter-tensor objective.
Kst,Ktt,_,_=kernels(N)
E=Bm@Kst
chosen=[]; history=[]
for j in range(k):
    best=None
    for i in range(128):
        if i in chosen: continue
        inds=chosen+[i]
        Ei=E[:,inds]
        captured=np.sum(Ei*solve(Ktt[np.ix_(inds,inds)],Ei.T,assume_a='pos').T)
        if best is None or captured>best[0]: best=(captured,i)
    chosen.append(best[1]); history.append(best[0])
starts['greedy']=N[chosen].copy()
print('greedy source indices',chosen,flush=True)
# Deterministic spherical clustering of weight directions.
rng=np.random.default_rng(123)
C=N[[rng.integers(128)]].copy()
importance=np.sum(Bm**2,axis=0)
for j in range(1,k):
    dist=np.maximum(0,1-(N@C.T).max(1))
    weights=importance*dist*dist
    idx=rng.choice(128,p=weights/weights.sum())
    C=np.vstack([C,N[idx]])
for j in range(100):
    labels=(N@C.T).argmax(1)
    Cnew=np.array([(N[labels==i]*importance[labels==i,None]).sum(0) if np.any(labels==i) else C[i] for i in range(k)])
    Cnew/=np.linalg.norm(Cnew,axis=1,keepdims=True)
    if np.linalg.norm(Cnew-C)<1e-10: break
    C=Cnew
starts['clusters']=C
results={}
for name,U0 in starts.items():
    begin=time.time()
    count=[0]
    def callback(x):
        count[0]+=1
        if count[0]%200==0:
            print(name,'iteration',count[0],'residual',objective(x,False),flush=True)
    initial=objective(U0.ravel(),False)
    res=minimize(objective,U0.ravel(),jac=True,method='L-BFGS-B',
                 options={'maxiter':1000,'maxcor':25,'ftol':1e-11,'gtol':1e-6,'maxls':35},callback=callback)
    U=res.x.reshape(k,128); U/=np.linalg.norm(U,axis=1,keepdims=True)
    D=outgoing(U)
    np.savez('/work/factor_'+name+'.npz',U=U,D=D,objective=res.fun,initial=initial)
    results[name]=float(res.fun)
    print(name,'initial',initial,'final',res.fun,'iterations',res.nit,
          'seconds',time.time()-begin,'status',res.message,flush=True)
print('weight-only residuals',results)
