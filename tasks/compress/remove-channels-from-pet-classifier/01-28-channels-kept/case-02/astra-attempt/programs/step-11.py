# WHY: Refine the selected weight-only decomposition with more tensor degrees and report structural errors and weight magnitudes.
import sys,time,numpy as np
sys.path.insert(0,'/work')
from affine_tensor import AffineProblem
from scipy.optimize import minimize
p=AffineProblem(degree=64)
bounds=[(None,None)]*(28*128)+[(-.3,.3)]*28
best=None
starts=[np.load('/work/affine_narrow_coords.npy')]
for seed in range(12):
    starts.append(np.r_[p.init(seed+30).ravel(),np.full(28,p.t0)])
for j,x in enumerate(starts):
    tm=time.time()
    r=minimize(p.calc,x,jac=True,bounds=bounds,method='L-BFGS-B',
               options=dict(maxiter=1600,ftol=2e-12,gtol=3e-6,maxcor=24,maxls=30))
    print('start',j,'iterations',r.nit,'seconds',round(time.time()-tm,2),'loss',r.fun,flush=True)
    if best is None or r.fun<best[0]: best=(r.fun,r.x.copy(),j)
np.save('/work/refined_coords.npy',best[1])
d=p.save(best[1],'/work/refined.npz')
print('best',best[2],'relative tensor error',best[0]/p.const)
print('offset quantiles',np.quantile(d['t'],[0,.1,.5,.9,1]))
print('L norm',np.linalg.norm(d['L']),'D norm',np.linalg.norm(d['D']))
for k,z in np.load('/work/refined.npz').items():
    print(k,'norm',np.linalg.norm(z),'maxabs',np.max(np.abs(z)))
np.savez('/work/refined_summary.npz',loss=best[0],constant=p.const,start=best[2],degree=64)
