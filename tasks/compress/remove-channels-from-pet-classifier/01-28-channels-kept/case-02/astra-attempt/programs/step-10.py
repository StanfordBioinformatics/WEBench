# WHY: Compare structural tensor factorizations solely by algebraic weight reconstruction error.
import sys,time,numpy as np
sys.path.insert(0,'/work')
from affine_tensor import AffineProblem
from scipy.optimize import minimize
p=AffineProblem()
init=np.load('/work/affine_init.npy')
for label,lo,hi in [('fixed',p.t0,p.t0),('narrow',-.3,.3),('wide',-2.,3.)]:
    best=None
    for seed in range(3):
        x=init.copy() if seed==0 else np.r_[p.init(seed+10).ravel(),np.full(28,p.t0)]
        bounds=[(None,None)]*(28*128)+[(lo,hi)]*28
        tm=time.time()
        r=minimize(p.calc,x,jac=True,bounds=bounds,method='L-BFGS-B',
                   options=dict(maxiter=1800,ftol=2e-12,gtol=2e-6,maxcor=24,maxls=30))
        d=p.save(r.x,f'/work/affine_{label}_{seed}.npz')
        print(label,seed,'iterations',r.nit,'seconds',round(time.time()-tm,2),
              'loss',r.fun,'relative',r.fun/p.const,'offset quantiles',np.quantile(d['t'],[0,.1,.5,.9,1]).round(4),
              'Lnorm',round(np.linalg.norm(d['L']),4),'Dnorm',round(np.linalg.norm(d['D']),4),flush=True)
        if best is None or r.fun<best[0]: best=(r.fun,r.x.copy())
    np.save(f'/work/affine_{label}_coords.npy',best[1])
    p.save(best[1],f'/work/affine_{label}.npz')
