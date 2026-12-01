# WHY: Remove an artificial optimisation bound while retaining the same weight-only criterion.
import sys, time, numpy as np
sys.path.insert(0,'/work')
from tensor_multiscale import MultiScaleCompressor
from scipy.optimize import minimize
M=MultiScaleCompressor()
starts=[('best',np.load('/work/best_multiscale.npz')['x']),
        ('basin0',np.load('/work/multiscale_runseed0.npz')['x']),
        ('basin23',np.load('/work/multiscale_runseed23.npz')['x']),
        ('seed31',M.initial(31)),('seed32',M.initial(32)),('seed33',M.initial(33))]
best=(np.inf,None)
for name,x in starts:
    start=time.time()
    result=minimize(M.evaluate,x,jac=True,method='L-BFGS-B',
                    bounds=[(None,None)]*2048+[(-2.,8.)]*16,
                    options={'maxiter':500,'maxcor':25,'ftol':1e-11,'gtol':1.5e-7,'maxls':25})
    loss,arrays,info=M.evaluate(result.x,details=True)
    np.savez(f'/work/final_run{name}.npz',x=result.x,loss=loss)
    print(name,'objective',loss,'tensor residual',info['residual'],
          'iterations',result.nit,'seconds',round(time.time()-start,2),
          'thresholds',np.round(info['t'],3),flush=True)
    if loss<best[0]:
        best=(loss,result.x.copy())
        np.savez('/work/answer.npz',**{k:np.asarray(v,dtype=np.float64) for k,v in arrays.items()})
        np.savez('/work/best_multiscale_final.npz',x=result.x,loss=loss)
print('best final weight criterion',best[0])
