# WHY: Resolve local minima using only the fixed parameter-tensor objective, then write the best algebraic compression.
import numpy as np, sys, time, glob
from scipy.optimize import minimize
from scipy.special import ndtr
sys.path.insert(0,'/work')
from tensor_objective_v2 import objective, outgoing, unpack, constant
Z=np.load('/work/tensor_setup_v2.npz'); Z1=np.load('/work/tensor_setup.npz')
A=np.load('/work/source_weights.npz')
bestfile=min(glob.glob('/work/factor_v2_*.npz'),key=lambda f:float(np.load(f)['objective']))
best=np.load(bestfile); bestx=best['x'].copy(); bestvalue=float(best['objective'])
starts={}
for name in ['pairs','greedy']:
    old=np.load('/work/factor_'+name+'.npz')
    R=np.linalg.solve(Z1['N'].T,old['U'].T).T@Z['N']
    scale=np.linalg.norm(R,axis=1)
    starts[name]=np.r_[(R/scale[:,None]).ravel(),float(Z1['t0'])/scale]
importance=np.sum(Z['Bm']**2,axis=0)
N=Z['N']
for seed in range(8):
    rng=np.random.default_rng(9000+seed)
    C=N[[rng.integers(128)]].copy()
    for j in range(1,28):
        dist=np.maximum(0,1-(N@C.T).max(1))
        prob=importance*dist*dist
        C=np.vstack([C,N[rng.choice(128,p=prob/prob.sum())]])
    for j in range(60):
        labels=(N@C.T).argmax(1)
        Cn=np.array([(N[labels==i]*importance[labels==i,None]).sum(0) if np.any(labels==i) else C[i] for i in range(28)])
        Cn/=np.linalg.norm(Cn,axis=1,keepdims=True)
        if np.linalg.norm(Cn-C)<1e-9: break
        C=Cn
    starts['cluster'+str(seed)]=np.r_[C.ravel(),np.full(28,-.1)]
bounds=[(None,None)]*(28*128)+[(-2.,5.)]*28
for name,x0 in starts.items():
    begin=time.time()
    res=minimize(objective,x0,jac=True,method='L-BFGS-B',bounds=bounds,
        options={'maxiter':1500,'maxcor':35,'ftol':1e-11,'gtol':1e-6,'maxls':40})
    print(name,'tensor residual',res.fun,'iterations',res.nit,'seconds',time.time()-begin,flush=True)
    if res.fun<bestvalue:
        bestvalue=float(res.fun); bestx=res.x.copy(); bestfile=name
U,t,_=unpack(bestx); D=outgoing(U,t)
np.savez('/work/factor_best.npz',U=U,t=t,D=D,x=bestx,objective=bestvalue)
ts=Z['t']
ms=np.exp(-ts*ts/2)/np.sqrt(2*np.pi)+ts*ndtr(ts)
mc=np.exp(-t*t/2)/np.sqrt(2*np.pi)+t*ndtr(t)
weights=dict(conv6_w=(U@Z['T']).reshape(28,128,7,1),
             conv6_b=U@Z['tb']+t,fc1_w=D,
             fc1_b=A['fc1_b']+Z['B']@ms-D@mc)
np.savez('/work/answer.npz',**{k:np.asarray(v,dtype=np.float64) for k,v in weights.items()})
print('selected initialization',bestfile,'objective',bestvalue,'fraction',bestvalue/constant)
print('fc1 bias change norm',np.linalg.norm(weights['fc1_b']-A['fc1_b']))
for k,v in weights.items():
    print(k,v.shape,'max magnitude',np.max(np.abs(v)),'finite',np.all(np.isfinite(v)))
