# WHY: Refine and rank candidates solely by the local and pooled weight-tensor objectives.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys,time,shutil,numpy as np
from scipy.optimize import minimize
sys.path.insert(0,'/work')
from weight_compress import TensorCompression
from pooled_compress import PooledTensorCompression
bounds=[(None,None)]*(24*128)+[(-2.5,3.5)]*24
M=TensorCompression()
starts=[(M.evaluate(np.load('/work/tensor_cluster_1.npy'))[0],'/work/tensor_cluster_1.npy'),
        (M.evaluate(np.load('/work/tensor_cluster_0.npy'))[0],'/work/tensor_cluster_0.npy'),
        (M.evaluate(np.load('/work/tensor_paired_0.npy'))[0],'/work/tensor_paired_0.npy')]
for seed in range(2,18):
    result=minimize(M.evaluate,M.initialize(seed),jac=True,method='L-BFGS-B',bounds=bounds,
                    options={'maxiter':450,'ftol':1e-11,'gtol':2e-7,'maxcor':20})
    path=f'/work/local_seed_{seed}.npy'
    np.save(path,result.x)
    starts.append((float(result.fun),path))
    print('local seed',seed,'tensor residual',float(result.fun))
starts.sort()
print('best local starts',starts[:5])
P=PooledTensorCompression()
pooled_results=[]
for rank,(_,path) in enumerate(starts[:4]):
    start=time.time()
    result=minimize(P.evaluate,np.load(path),jac=True,method='L-BFGS-B',bounds=bounds,
                    options={'maxiter':450,'ftol':1e-11,'gtol':2e-7,'maxcor':20,'maxls':30})
    stem=f'/work/pooled_{rank}'
    np.save(stem+'.npy',result.x)
    out=P.save(result.x,stem+'.npz')
    pooled_results.append((float(out['loss']),stem))
    print('pooled',rank,'start',path,'residual',out['loss'],'iterations',result.nit,
          'seconds',round(time.time()-start,1),'status',result.message)
pooled_results.sort()
best=pooled_results[0][1]
shutil.copyfile(best+'.npz','/work/answer.npz')
shutil.copyfile(best+'.npy','/work/selected_parameters.npy')
print('selected by weight-tensor residual:',pooled_results)
np.savez('/work/selection_record.npz',
         objective=np.array([a for a,b in pooled_results]),
         path=np.array([b for a,b in pooled_results]))
