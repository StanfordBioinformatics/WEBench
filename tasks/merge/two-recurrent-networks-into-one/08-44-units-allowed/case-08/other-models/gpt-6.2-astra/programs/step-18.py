# WHY: Minimize the weight-only oblique-projection objective and retain the lowest-residual stable projection.
import sys;sys.path.insert(0,'/work')
from freqred import *
from threadpoolctl import threadpool_limits
with threadpool_limits(limits=1):
 o=setup(W)
 best=None
 for kval in [.1,.5,1.,2.,8.]:
  x0=init_pg(o,kval)
  res=opt.minimize(pg_obj,x0,args=(o,),jac=True,method='BFGS',options={'maxiter':500,'gtol':1e-7})
  K,L=getpg(res.x)
  rad=max(abs(la.eigvals(L@o['D']@K)))
  print(kval,'iters',res.nit,'cost',np.exp(res.fun),'rho',rad,'grad',la.norm(res.jac))
  if rad<1 and (best is None or res.fun<best[0]): best=(res.fun,res.x)
 assert best is not None
 np.save('/work/proj.npy',best[1])
