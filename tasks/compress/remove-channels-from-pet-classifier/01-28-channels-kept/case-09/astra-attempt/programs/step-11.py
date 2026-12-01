# WHY: Measure downstream path-weight discrepancies, not network outputs or activations.
import sys, numpy as np
sys.path.insert(0,'/work')
from pool_tensor import PoolTensor
D=np.load('/work/tensor_source.npz'); M=np.load('/work/pool_metric.npz')
F2=np.asarray(W['fc2_w'],float)
F=D['F']
readout=F2.T@F2
print('fc2 Gram diagonal quantiles',np.quantile(np.diag(readout),[0,.1,.5,.9,1]))
weights={
    'fc1':np.eye(128),
    'fc2_composed':readout,
    'fc2_diagonal':np.diag(np.diag(readout))
}
source={}
for name,Omega in weights.items():
    ev,U=np.linalg.eigh(Omega)
    R=(np.sqrt(np.maximum(ev,0))[:,None]*U.T)
    obj=PoolTensor(M['G'],M['B'],M['rh'],M['wh'],R@F)
    source[name]=obj.total
    print(name,'source tensor squared norm',obj.total)
    for solution in ['tensor_solution','pool_solution']:
        P=np.load('/work/'+solution+'.npz')['P']
        x=(P@obj.root).ravel()
        val=obj.calc(x,False)[0]
        print(' ',solution,'residual',val,'relative',val/obj.total)
np.savez('/work/path_energies.npz',**source)
