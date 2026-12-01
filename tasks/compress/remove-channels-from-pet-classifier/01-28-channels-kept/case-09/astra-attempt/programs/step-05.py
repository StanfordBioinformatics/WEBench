# WHY: Optimize the previously stated weight-tensor objective, then export an algebraic compression candidate.
import numpy as np, sys, time
sys.path.insert(0,'/work')
from tensor_reduce import TensorReduce, kernel
D=np.load('/work/tensor_source.npz')
obj=TensorReduce(D['V'],D['F'])
X=np.load('/work/tensor_init.npz')['X']
start=time.time()
res=obj.optimize(X,maxiter=1200)
loss,Q,C=obj.calc(res.x,False)
print('optimizer',res.message,'iterations',res.nit,'calls',obj.calls,'seconds',time.time()-start)
print('objective',loss,'fraction',loss/obj.total,'gradient norm',np.linalg.norm(res.jac))
P,C,newfb=obj.export(res.x,D['A'],D['b'],D['fb'],'/work/tensor_candidate.npz')
print('mixing matrix norms',np.quantile(np.linalg.norm(P,axis=1),[0,.1,.5,.9,1]))
print('mixing matrix extrema',P.min(),P.max())
print('new centered biases',np.quantile(P@D['beta'],[0,.1,.5,.9,1]))
print('new bias shift',np.quantile(newfb-D['fb'],[0,.1,.5,.9,1]))
print('new outgoing column norms',np.quantile(np.linalg.norm(C,axis=0),[0,.1,.5,.9,1]))
# Report separate discrepancies in the same weight tensors.
V=obj.V; norm=obj.norm; T=obj.T
for p,c in zip([1,2,4,6,8],[.25,1/(4*np.pi),1/(48*np.pi),1/(160*np.pi),5/(1792*np.pi)]):
    source=np.sum((D['F'].T@D['F'])*(norm[:,None]*norm[None,:])*(T@T.T)**p)*c
    cross=np.sum((D['F'].T@C)*norm[:,None]*(T@Q.T)**p)*c
    target=np.sum((C.T@C)*(Q@Q.T)**p)*c
    print('degree',p,'source',source,'residual',source-2*cross+target)
np.savez('/work/tensor_solution.npz',x=res.x,P=P,C=C,loss=loss)
