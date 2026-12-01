# WHY: Factor weight tensors with the fixed classifier metric and a quadratic-trace penalty; no network evaluations or examples are used.
from pathlib import Path
import sys,numpy as np,time
src=Path('/work/tensor_compress.py').read_text()
src=src.replace('def __init__(self, orders=6):','def __init__(self, orders=6, trace_weight=1.0):')
src=src.replace("self.F=self.Z['fc1_w']",
"""self.Fsource=self.Z['fc1_w']
        metric=np.load('/work/classifier_metric.npz')
        self.S=metric['S']; self.Si=metric['Si']
        self.F=self.S@self.Fsource
        self.trace_weight=trace_weight""")
src=src.replace('self.ridge=1e-7',
'''self.trace_target=self.H[2].sum(axis=1)
        self.ridge=1e-7''')
src=src.replace('L=np.linalg.solve(kernel,cross.T).T',
'''kernel+=self.trace_weight*np.outer(r[2],r[2])
        cross+=self.trace_weight*np.outer(self.trace_target,r[2])
        L=np.linalg.solve(kernel,cross.T).T''')
src=src.replace('val=self.const.sum()-np.sum(L*cross)',
'''val=self.const.sum()+self.trace_weight*(self.trace_target@self.trace_target)-np.sum(L*cross)''')
src=src.replace('return val,v,t,L,np.array(errors)',
'''errors.append(self.trace_weight*np.linalg.norm(self.trace_target-L@r[2])**2)
            return val,v,t,L,np.array(errors)''')
src=src.replace("VPT=np.einsum('jd,ped->pje',v,self.P,optimize=True)",
'''dt+=2*self.trace_weight*((LL@r[2])-L.T@self.trace_target)*dr[2]
        VPT=np.einsum('jd,ped->pje',v,self.P,optimize=True)''')
src=src.replace('val,v,t,L,errors=self.objective(z,detail=True)',
'''val,v,t,L,errors=self.objective(z,detail=True)
        L=self.Si@L''')
src=src.replace('self.F@scalar-fw@(phi+t*p)','self.Fsource@scalar-fw@(phi+t*p)')
Path('/work/tensor_robust.py').write_text(src)
sys.path.insert(0,'/work')
from tensor_robust import TensorFactorizer
from scipy.optimize import minimize
f=TensorFactorizer()
z=f.initial()
val,grad=f.objective(z)
rng=np.random.default_rng(903)
for k in range(2):
    d=rng.normal(size=z.shape);d/=np.linalg.norm(d)
    ep=1e-5
    fd=(f.objective(z+ep*d)[0]-f.objective(z-ep*d)[0])/(2*ep)
    print('robust parameter-gradient check',grad@d,fd)
best=None
for seed in [-1,0,17,53]:
    z=np.load('/work/tensor_best.npy') if seed==-1 else f.initial(seed)
    start=time.time()
    res=minimize(f.objective,z,jac=True,method='L-BFGS-B',
                 bounds=[(None,None)]*(12*128)+[(-1.,6.)]*12,
                 options={'maxiter':800,'maxcor':30,'ftol':2e-11,'gtol':3e-6,'maxls':30})
    inf=f.objective(res.x,detail=True)
    np.save(f'/work/robust_opt_{seed}.npy',res.x)
    f.export(res.x,f'/work/robust_opt_{seed}.npz')
    print('seed',seed,'loss',res.fun,'iters',res.nit,'seconds',round(time.time()-start,2))
    print('tensor/trace errors',np.round(inf[-1],5),'thresholds',np.round(inf[2],3))
    if best is None or res.fun<best[0]:
        best=(res.fun,seed,res.x)
np.save('/work/robust_best.npy',best[2])
f.export(best[2],'/work/robust_best.npz')
print('selected weight-objective minimum',best[1],best[0])
