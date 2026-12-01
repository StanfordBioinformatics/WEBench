# WHY: Optimise the final multiscale weight-only criterion; retain its lowest-objective candidate.
import sys, time, shutil, numpy as np
sys.path.insert(0,'/work')
from tensor_multiscale import MultiScaleCompressor
from scipy.optimize import minimize
shutil.copyfile('/work/answer.npz','/work/nominal_candidate.npz')
M=MultiScaleCompressor()
starts=[('nominal',np.load('/work/best_tensor12.npz')['x']),
        ('seed0',M.initial(0)),('seed22',M.initial(22)),('seed23',M.initial(23))]
best=(np.inf,None)
for name,x in starts:
    start=time.time()
    result=minimize(M.evaluate,x,jac=True,method='L-BFGS-B',
                    bounds=[(None,None)]*2048+[(-2.,3.)]*16,
                    options={'maxiter':500,'maxcor':25,'ftol':1e-11,'gtol':2e-7,'maxls':25})
    loss,arrays,info=M.evaluate(result.x,details=True)
    np.savez(f'/work/multiscale_run{name}.npz',x=result.x,loss=loss)
    print(name,'objective',loss,'tensor residual',info['residual'],
          'iterations',result.nit,'seconds',round(time.time()-start,2),
          'thresholds',np.round(info['t'],3),flush=True)
    if loss<best[0]:
        best=(loss,result.x.copy())
        np.savez('/work/answer.npz',**{k:np.asarray(v,dtype=np.float64) for k,v in arrays.items()})
        np.savez('/work/best_multiscale.npz',x=result.x,loss=loss)
print('final-criterion best',best[0])
