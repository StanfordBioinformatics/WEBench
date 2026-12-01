# WHY: Optimize the fixed parameter-tensor factorization from several initial bases, without any behavioral scoring.
import sys,time,numpy as np
sys.path.insert(0,'/work')
from tensor_compress import TensorFactorizer
from scipy.optimize import minimize
f=TensorFactorizer()
bounds=[(None,None)]*(12*128)+[(-1.,6.)]*12
best=None
for seed in [0,17,53,109]:
    z=np.load('/work/tensor_start.npy') if seed==0 else f.initial(seed)
    start=time.time()
    res=minimize(f.objective,z,jac=True,method='L-BFGS-B',bounds=bounds,
                 options={'maxiter':600,'maxcor':30,'ftol':2e-11,'gtol':2e-6,'maxls':30})
    info=f.objective(res.x,detail=True)
    np.save(f'/work/tensor_opt_{seed}.npy',res.x)
    f.export(res.x,f'/work/tensor_opt_{seed}.npz')
    print('seed',seed,'loss',res.fun,'iterations',res.nit,'seconds',round(time.time()-start,2))
    print('order errors',np.round(info[-1],6),'thresholds',np.round(info[2],4))
    print('gradient norm',np.linalg.norm(res.jac))
    if best is None or res.fun<best[0]:
        best=(res.fun,seed,res.x)
np.save('/work/tensor_best.npy',best[2])
f.export(best[2],'/work/tensor_best.npz')
print('best seed and objective',best[1],best[0])
# A contraction of the quadratic parameter tensor with the identity.
val,v,t,L,errors=f.objective(best[2],detail=True)
r,dr=f.ratios(t)
trace_source=f.H[2].sum(1)
trace_candidate=(L*r[2][None,:]).sum(1)
print('quadratic trace norms/source, candidate, difference',
      np.linalg.norm(trace_source),np.linalg.norm(trace_candidate),np.linalg.norm(trace_source-trace_candidate))
C=np.load('/work/tensor_best.npz')
for name in C.files:
    print(name,'norm',np.linalg.norm(C[name]),'max abs',np.abs(C[name]).max())
