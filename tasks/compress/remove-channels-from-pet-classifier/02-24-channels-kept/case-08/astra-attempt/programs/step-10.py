# WHY: Solve the specified joint weight-tensor decomposition from multiple initial factors.
import numpy as np,sys,time
sys.path.insert(0,'/work')
from multi_tensor import make_object
from tensor_factor import spherical_init
T=np.load('/work/tensor_source.npz')
M=np.load('/work/spatial_metrics.npz')
obj=make_object()
initial=np.load('/work/multi_initial.npz')
starts=[('simple89',initial['V'],initial['t'])]
for seed in [17,37,73,109]:
    starts.append((str(seed),spherical_init(M['X'],obj.Bm,24,seed),float(T['t0'])))
best=None
for name,V,t in starts:
    start=time.time()
    res=obj.optimize(V,t,iterations=650)
    loss,V,t,C,pieces,means=obj.calc(res.x,detail=True)
    print('start',name,'seconds',round(time.time()-start,2),'iterations',res.nit,
          'loss',loss,'model losses',pieces.sum(1),
          'bias range',np.round(np.quantile(t,[0,.25,.5,.75,1]),4))
    np.savez(f'/work/factor_multi_{name}.npz',z=res.x,V=V,t=t,C=C,loss=loss,pieces=pieces,means=means)
    if best is None or loss<best[0]:
        best=(loss,name)
print('best joint weight factor',best)
