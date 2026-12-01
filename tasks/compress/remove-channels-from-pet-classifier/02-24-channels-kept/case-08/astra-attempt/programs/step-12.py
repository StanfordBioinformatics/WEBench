# WHY: Refine the weight-only tensor factorization through degree 16, with no behavioral measurements.
import numpy as np,sys,time
sys.path.insert(0,'/work')
from multi_tensor import MultiTensor
from tensor_factor import spherical_init
T=np.load('/work/tensor_source.npz')
M=np.load('/work/spatial_metrics.npz')
degree=16
rhow=.75
wcol=np.array([(8+2*sum((8-d)*rhow**(p*d) for d in range(1,8)))/64
               for p in range(1,degree+1)])
wrow=np.array([(8-abs(d))/64 for d in range(-7,8)])
obj=MultiTensor(T['B'],T['t'],np.load('/work/output_metric.npy'),M['X'],M['Xi'],
                [(T['Q'][None],np.ones((1,degree)),0,.5),
                 (M['Qd'],wrow[:,None]*wcol[None,:],7,.5)],degree=degree)
P=np.load('/work/factor_multi_simple89.npz')
starts=[('refine',P['V'],P['t'])]
for seed in [151,211,271,331,401,461,521,601]:
    starts.append((str(seed),spherical_init(M['X'],obj.Bm,24,seed),float(T['t0'])))
best=(float('inf'),None)
for name,V,t in starts:
    st=time.time()
    res=obj.optimize(V,t,iterations=600)
    loss,V,t,C,pieces,means=obj.calc(res.x,detail=True)
    print(name,'seconds',round(time.time()-st,1),'iterations',res.nit,'loss',loss,
          'model losses',pieces.sum(1))
    np.savez(f'/work/factor16_{name}.npz',z=res.x,V=V,t=t,C=C,loss=loss,pieces=pieces,means=means)
    if loss<best[0]:
        best=(loss,name)
print('best degree-16 weight factor',best)
open('/work/best16.txt','w').write(best[1])
