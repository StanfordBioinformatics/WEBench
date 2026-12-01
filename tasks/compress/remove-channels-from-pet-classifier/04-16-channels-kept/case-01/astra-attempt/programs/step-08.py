# WHY: Refine the same weight-only factorisation with higher-degree tensors and multistart optimisation.
import sys, time, numpy as np
path='/work/tensor_compress.py'
code=open(path).read()
code=code.replace('def __init__(self, regularizer=0.0003):',
                  'def __init__(self, regularizer=0.0003, degree=12):')
code=code.replace("self.sourceout=G['sourceout']; self.h=G['h']; self.regularizer=regularizer",
"""self.sourceout=G['sourceout']
        rho=float(G['rho'])
        self.h=np.array([(8+2*sum((8-d)*rho**(d*m) for d in range(1,8)))/64 for m in range(1,degree+1)])
        self.h/=self.h[0]
        self.regularizer=regularizer""")
open('/work/tensor_compress12.py','w').write(code)
sys.path.insert(0,'/work')
from tensor_compress12 import TensorCompressor
from scipy.optimize import minimize
M=TensorCompressor()
starts=[('previous',np.load('/work/best_tensor.npz')['x'])]
starts += [(str(seed),M.initial(seed)) for seed in range(3,15)]
best=(np.inf,None)
for name,x in starts:
    start=time.time()
    result=minimize(M.evaluate,x,jac=True,method='L-BFGS-B',
                    bounds=[(None,None)]*2048+[(-2.,3.)]*16,
                    options={'maxiter':500,'maxcor':25,'ftol':1e-11,'gtol':1.5e-7,'maxls':25})
    loss,arrays,info=M.evaluate(result.x,details=True)
    np.savez(f'/work/tensor12_run{name}.npz',x=result.x,loss=loss)
    print('start',name,'loss',loss,'tensor residual',info['residual'],
          'iterations',result.nit,'seconds',round(time.time()-start,2),flush=True)
    if loss<best[0]:
        best=(loss,result.x.copy())
        np.savez('/work/answer.npz',**{k:np.asarray(v,dtype=np.float64) for k,v in arrays.items()})
        np.savez('/work/best_tensor12.npz',x=result.x,loss=loss)
print('best higher-degree tensor objective',best[0])
