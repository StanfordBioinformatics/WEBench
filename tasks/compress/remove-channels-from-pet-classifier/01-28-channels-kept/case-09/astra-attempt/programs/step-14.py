# WHY: Optimize the affine-aware tensor discrepancy and export a candidate using only algebraic weight transforms.
import sys, numpy as np, time
sys.path.insert(0,'/work')
from affine_tensor import AffineTensor
D=np.load('/work/tensor_source.npz'); M=np.load('/work/pool_metric.npz')
R=np.load('/work/path_metric.npz')['R']
obj=AffineTensor(M['G'],M['B'],M['rh'],M['wh'],R@D['F'])
base=AffineTensor(M['G'],M['B'],M['rh'],M['wh'],D['F'])
P0=np.load('/work/path_solution.npz')['P']
start=time.time()
res=obj.optimize(P0,maxiter=700)
loss,P,C,sig,beta=obj.calc(res.x,False)
P,C,fb=base.export(res.x,D['A'],D['b'],D['fb'],'/work/affine_candidate.npz')
print('optimizer',res.message,'iterations',res.nit,'seconds',time.time()-start)
print('weighted residual',loss,'relative',loss/obj.total)
print('unweighted residual',base.calc(res.x,False)[0],'source',base.total)
print('P row norm range',np.min(np.linalg.norm(P,axis=1)),np.max(np.linalg.norm(P,axis=1)))
print('new fc1 bias correction quantiles',np.quantile(fb-D['fb'],[0,.1,.5,.9,1]))
np.savez('/work/affine_solution.npz',x=res.x,P=P,C=C,loss=loss)
