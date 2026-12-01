# WHY: Define a downstream-aware metric entirely from weight Gram matrices, then optimize the same tensor factorization.
import sys, numpy as np, time
sys.path.insert(0,'/work')
from pool_tensor import PoolTensor
D=np.load('/work/tensor_source.npz'); M=np.load('/work/pool_metric.npz')
F=D['F']; F2=np.asarray(W['fc2_w'],float)
base=PoolTensor(M['G'],M['B'],M['rh'],M['wh'],F)
readout=F2.T@F2
joint=F@base.Kss@F.T
norm=np.sqrt(np.maximum(np.diag(joint),1e-12))
corr=np.clip(joint/norm[:,None]/norm[None,:],-1,1)
# PSD angular Gram modulation plus a diagonal floor: all terms are functions of weights.
angular=.25+np.arcsin(corr)/(2*np.pi)
Omega=readout*angular + .5*np.diag(np.diag(readout))
Omega+=.2*np.mean(np.diag(readout))*np.eye(128)
Omega*=128/np.trace(Omega)
eig,U=np.linalg.eigh(Omega)
R=np.sqrt(eig)[:,None]*U.T
obj=PoolTensor(M['G'],M['B'],M['rh'],M['wh'],R@F)
P0=np.load('/work/pool_solution.npz')['P']
initial=obj.calc((P0@obj.root).ravel(),False)[0]
print('metric eigenvalues',np.quantile(eig,[0,.1,.5,.9,1]))
print('source weighted norm',obj.total,'initial weighted residual',initial)
start=time.time()
res=obj.optimize(P0,maxiter=600)
loss,P,C,nc=obj.calc(res.x,False)
P,C,fb=base.export(res.x,D['A'],D['b'],D['fb'],'/work/path_candidate.npz')
print('optimizer',res.message,'iterations',res.nit,'seconds',time.time()-start)
print('weighted residual',loss,'relative',loss/obj.total)
print('unweighted residual',base.calc(res.x,False)[0])
np.savez('/work/path_solution.npz',x=res.x,P=P,C=C,loss=loss)
np.savez('/work/path_metric.npz',Omega=Omega,R=R)
