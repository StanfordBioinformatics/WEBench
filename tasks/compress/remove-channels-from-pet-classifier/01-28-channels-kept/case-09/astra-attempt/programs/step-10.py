# WHY: Minimize the pooling-aware discrepancy between weight tensors and export the resulting candidate.
import sys, numpy as np, time
sys.path.insert(0,'/work')
from pool_tensor import PoolTensor
D=np.load('/work/tensor_source.npz'); M=np.load('/work/pool_metric.npz')
obj=PoolTensor(M['G'],M['B'],M['rh'],M['wh'],D['F'])
P0=np.load('/work/tensor_solution.npz')['P']
start=time.time()
res=obj.optimize(P0,maxiter=700)
loss,P,C,nc=obj.calc(res.x,False)
P,C,fb=obj.export(res.x,D['A'],D['b'],D['fb'],'/work/pool_candidate.npz')
print('optimizer',res.message,'iterations',res.nit,'calls',obj.calls,'seconds',time.time()-start)
print('objective',loss,'fraction',loss/obj.total,'gradient norm',np.linalg.norm(res.jac))
print('mixing row norms',np.quantile(np.linalg.norm(P,axis=1),[0,.1,.5,.9,1]))
print('mixing extrema',P.min(),P.max())
print('mean centered biases',np.quantile(P@D['beta'],[0,.1,.5,.9,1]))
print('fc1 bias correction',np.quantile(fb-D['fb'],[0,.1,.5,.9,1]))
print('outgoing column norms',np.quantile(np.linalg.norm(C,axis=0),[0,.1,.5,.9,1]))
np.savez('/work/pool_solution.npz',x=res.x,P=P,C=C,loss=loss)
