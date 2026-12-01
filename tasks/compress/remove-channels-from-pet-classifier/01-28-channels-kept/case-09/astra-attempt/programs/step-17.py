# WHY: Optimize the permitted independent biases and filter weights using only the fixed tensor objective.
import sys, numpy as np, time
sys.path.insert(0,'/work')
from affine_free import AffineFree
D=np.load('/work/tensor_source.npz'); M=np.load('/work/pool_metric.npz')
R=np.load('/work/path_metric.npz')['R']
obj=AffineFree(M['G'],M['B'],M['rh'],M['wh'],R@D['F'])
base=AffineFree(M['G'],M['B'],M['rh'],M['wh'],D['F'])
P0=np.load('/work/final_solution.npz')['P']
start=time.time()
res=obj.optimize(P0,maxiter=1100)
loss,P,C,sig,beta=obj.calc(res.x,False)
P,C,fb=base.export(res.x,D['A'],D['b'],D['fb'],'/work/free_candidate.npz')
extra=res.x[-28:]
penalty=obj.bias_penalty*np.sum(extra**2)
print('optimizer',res.message,'iterations',res.nit,'seconds',time.time()-start)
print('objective',loss,'tensor-only relative',(loss-penalty)/obj.total,'bias penalty',penalty)
print('extra offsets',np.quantile(extra,[0,.1,.25,.5,.75,.9,1]))
print('mixing row norms',np.quantile(np.linalg.norm(P,axis=1),[0,.5,1]))
print('fc1 bias correction',np.quantile(fb-D['fb'],[0,.1,.5,.9,1]))
print('conv6 weight magnitudes',np.max(np.abs(P@D['A'])))
np.savez('/work/free_solution.npz',x=res.x,P=P,C=C,loss=loss)
