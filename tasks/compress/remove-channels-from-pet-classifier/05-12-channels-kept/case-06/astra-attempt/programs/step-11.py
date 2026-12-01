# WHY: Refine the parameter-tensor decomposition using composed conv5/conv6 weight geometry, without behavioral data.
from pathlib import Path
import sys,numpy as np,time
src=Path('/work/tensor_robust.py').read_text()
src=src.replace("geo=np.load('/work/pooled_weight_geometry.npz')",
                "geo=np.load('/work/upstream_weight_geometry.npz')\n        self.mass=8*geo['mass']")
src=src.replace('np.mean(G**n,axis=0)',"np.einsum('p,pij->ij',self.mass,G**n,optimize=True)")
src=src.replace('np.mean(powers_s[n],axis=0)',"np.einsum('p,pij->ij',self.mass,powers_s[n],optimize=True)")
src=src.replace('np.mean(powers_q[n],axis=0)',"np.einsum('p,pij->ij',self.mass,powers_q[n],optimize=True)")
src=src.replace('dv=(2/len(self.P))*',
                'Rself*=self.mass[:,None,None]\n        Rcross*=self.mass[:,None,None]\n        dv=2*')
src=src.replace('self.P.mean(0)',"np.einsum('p,pij->ij',self.mass,self.P,optimize=True)")
src=src.replace('Q.mean(0)',"np.einsum('p,pij->ij',self.mass,Q,optimize=True)")
src=src.replace('S.mean(0)',"np.einsum('p,pij->ij',self.mass,S,optimize=True)")
src=src.replace('np.mean(S*S,axis=0)',"np.einsum('p,pij->ij',self.mass,S*S,optimize=True)")
Path('/work/tensor_upstream.py').write_text(src)
sys.path.insert(0,'/work')
from tensor_upstream import TensorFactorizer
from tensor_robust import TensorFactorizer as Previous
from scipy.optimize import minimize
f=TensorFactorizer()
old=Previous()
_,vo,to,_,_=old.objective(np.load('/work/robust_best.npy'),detail=True)
v=(vo@old.Xi)@f.X
sc=np.linalg.norm(v,axis=1)
zold=np.r_[(v/sc[:,None]).ravel(),to/sc]
val,grad=f.objective(zold)
rng=np.random.default_rng(816)
for i in range(2):
    d=rng.normal(size=zold.shape);d/=np.linalg.norm(d)
    ep=1e-5
    fd=(f.objective(zold+ep*d)[0]-f.objective(zold-ep*d)[0])/(2*ep)
    print('upstream tensor gradient check',grad@d,fd)
print('source weighted tensor norms',np.round(f.const,5))
best=None
for seed in [-1,0,17,53,109,227]:
    z=zold if seed==-1 else f.initial(seed)
    start=time.time()
    res=minimize(f.objective,z,jac=True,method='L-BFGS-B',
                 bounds=[(None,None)]*(12*128)+[(-1.,6.)]*12,
                 options={'maxiter':900,'maxcor':30,'ftol':2e-11,'gtol':3e-6,'maxls':30})
    inf=f.objective(res.x,detail=True)
    np.save(f'/work/upstream_opt_{seed}.npy',res.x)
    f.export(res.x,f'/work/upstream_opt_{seed}.npz')
    print('seed',seed,'loss',res.fun,'iters',res.nit,'seconds',round(time.time()-start,2))
    print('tensor/trace errors',np.round(inf[-1],4),'thresholds',np.round(inf[2],3))
    if best is None or res.fun<best[0]:
        best=(res.fun,seed,res.x)
np.save('/work/upstream_best.npy',best[2])
f.export(best[2],'/work/upstream_best.npz')
print('selected upstream weight-objective minimum',best[1],best[0])
