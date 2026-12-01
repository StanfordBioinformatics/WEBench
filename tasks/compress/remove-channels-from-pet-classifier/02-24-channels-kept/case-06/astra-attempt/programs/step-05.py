# WHY: Optimize only contractions of supplied weight tensors; select no weights using network behavior.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys,time,numpy as np
from scipy.optimize import minimize
sys.path.insert(0,'/work')
from weight_compress import TensorCompression
M=TensorCompression()
bounds=[(None,None)]*(24*128)+[(-2.5,3.5)]*24
records=[]
for kind,seed in [('cluster',0),('cluster',1),('hybrid',0),('paired',0)]:
    start=time.time()
    x=M.initialize(seed,kind)
    result=minimize(M.evaluate,x,jac=True,method='L-BFGS-B',bounds=bounds,
                    options={'maxiter':700,'ftol':1e-11,'gtol':2e-7,'maxcor':20,'maxls':30})
    stem=f'/work/tensor_{kind}_{seed}'
    np.save(stem+'.npy',result.x)
    out=M.save(result.x,stem+'.npz')
    print(kind,seed,'residual',out['loss'],'iterations',result.nit,
          'status',result.message,'seconds',round(time.time()-start,2),
          'C norm',out['coeff_norm'],'fc1 norm',out['fc_norm'],
          'kernel condition',out['condition'])
    print('new standardized biases',np.round(np.sort(out['beta']),3))
    records.append((out['loss'],kind,seed))
records.sort()
print('weight-objective ranking',records)
np.savez('/work/tensor_ranking.npz',
         loss=np.array([x[0] for x in records]),
         kind=np.array([x[1] for x in records]),
         seed=np.array([x[2] for x in records]))
