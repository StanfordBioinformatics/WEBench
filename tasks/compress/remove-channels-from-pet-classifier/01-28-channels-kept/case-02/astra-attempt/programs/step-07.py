# WHY: Optimize a polynomial weight-tensor reconstruction objective, never using examples, labels, or network behavior.
import sys,time,numpy as np
sys.path.insert(0,'/work')
from tensor_factor import Problem
from scipy.optimize import minimize
p=Problem()
best=None
for seed in range(6):
    t=time.time()
    x=p.init(seed).ravel()
    r=minimize(p.calc,x,jac=True,method='L-BFGS-B',
               options=dict(maxiter=1800,ftol=2e-12,gtol=2e-6,maxcor=20,maxls=30))
    d=p.save(r.x,f'/work/tensor_seed{seed}.npz')
    np.save(f'/work/tensor_seed{seed}_coords.npy',r.x)
    print('seed',seed,'iterations',r.nit,'seconds',round(time.time()-t,2),
          'loss',d['loss'],'relative',d['loss']/p.const,'condition',d['cond'],
          'Lnorm',np.linalg.norm(d['L']),'Dnorm',np.linalg.norm(d['D']),flush=True)
    if best is None or r.fun<best[0]:
        best=(r.fun,seed,r.x.copy())
np.save('/work/best_tensor_coords.npy',best[2])
p.save(best[2],'/work/answer.npz')
np.savez('/work/optimization_summary.npz',seed=best[1],loss=best[0],constant=p.const)
print('best seed',best[1],'loss',best[0])
