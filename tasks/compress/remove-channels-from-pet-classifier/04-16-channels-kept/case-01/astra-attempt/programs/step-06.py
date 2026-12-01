# WHY: Optimise only algebraic weight-tensor discrepancies, with no behavioral data or network executions.
import sys, time, numpy as np
sys.path.insert(0,'/work')
from tensor_compress import TensorCompressor
from scipy.optimize import minimize
M=TensorCompressor()
best=None
for seed in [0,1,2]:
    x=M.initial(seed)
    start=time.time()
    count=[0]
    def cb(v):
        count[0]+=1
        if count[0]%100==0:
            print('seed',seed,'iteration',count[0],'tensor loss',M.evaluate(v,False),flush=True)
    result=minimize(M.evaluate,x,jac=True,method='L-BFGS-B',
                    bounds=[(None,None)]*2048+[(-2.,3.)]*16,
                    callback=cb,
                    options={'maxiter':400,'maxcor':20,'ftol':2e-11,'gtol':2e-7,'maxls':25})
    loss,arrays,info=M.evaluate(result.x,details=True)
    np.savez(f'/work/tensor_run{seed}.npz',x=result.x,loss=loss)
    print('seed',seed,'loss',loss,'unregularized residual',info['residual'],
          'iterations',result.nit,'seconds',round(time.time()-start,2),
          'thresholds',np.round(info['t'],3),'message',result.message,flush=True)
    if best is None or loss<best[0]:
        best=(loss,result.x.copy())
        np.savez('/work/answer.npz',**{k:np.asarray(v,dtype=np.float64) for k,v in arrays.items()})
        np.savez('/work/best_tensor.npz',x=result.x,loss=loss)
print('best weight-only objective',best[0])
