# WHY: Optimize a decomposition of supplied weight tensors; no examples or network evaluations are used.
import numpy as np
import sys,time
sys.path.insert(0,'/work')
from tensor_factor import TensorFactor,spherical_init,optimize
T=np.load('/work/tensor_source.npz')
metric=np.load('/work/output_metric.npy')
obj=TensorFactor(T['X'],T['B'],T['t'],metric)
best=None
for seed in [7,19,31,43,67,89]:
    start=time.time()
    V=spherical_init(T['X'],obj.Bm,24,seed)
    res=optimize(obj,V,float(T['t0']),iterations=550)
    loss,V,t,C,pieces,mu=obj.calc(res.x,detail=True)
    print('seed',seed,'seconds',round(time.time()-start,1),'iterations',res.nit,
          'loss',loss,'pieces',np.round(pieces,6),
          'bias range',np.round(np.quantile(t,[0,.25,.5,.75,1]),4))
    np.savez(f'/work/factor_simple_{seed}.npz',z=res.x,V=V,t=t,C=C,loss=loss)
    if best is None or loss<best[0]:
        best=(loss,seed)
print('best tensor factor',best)
