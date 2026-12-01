# WHY: Refine the same tensor factorisation with an output-weight metric derived solely from frozen fc2.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import numpy as np
import importlib.util, time
from scipy.optimize import minimize
from scipy.linalg import solve_triangular
spec=importlib.util.spec_from_file_location('pd','/work/pooled_decompose.py')
pd=importlib.util.module_from_spec(spec); spec.loader.exec_module(pd)
w=pd.w
F=w['fc2_w']-w['fc2_w'].mean(axis=0,keepdims=True)
FtF=F.T@F
fn=np.diag(FtF)
# Half-gate quadratic metric, regularised by a small isotropic term.
Q=.45*FtF/fn.mean()+.45*np.diag(fn/fn.mean())+.10*np.eye(128)
O=np.linalg.cholesky(Q).T
pd.ow=np.ones(128)
pd.Cb=(O@pd.C)*pd.gamma[None,:]
pd.CC=pd.Cb.T@pd.Cb
pd.cs=np.array([np.einsum('ij,lij,i,j->l',pd.CC,pd.Rs**p,al,al)
                for p,al in zip(pd.powers,pd.alpha)])
pd.cnpoint=pd.cs[:,6].sum()
pd.cnpool=(pd.cs@pd.wp).sum()
pd.weights=.75*pd.wp/pd.cnpool
pd.weights[6]+=.25/pd.cnpoint
pd.const=float((pd.cs@pd.weights).sum())
prior=np.load('/work/pooled_decomposition.npz')
best=np.inf
print('output metric eigenvalue range',np.linalg.eigvalsh(Q)[[0,-1]],flush=True)
for seed in range(8):
    start=time.time()
    if seed==0:
        U=prior['T']@pd.V
        U/=np.linalg.norm(U,axis=1,keepdims=True)
        tb=prior['tb']
    else:
        U=pd.init(100+seed)
        tb=np.full(28,.15)
    x=np.r_[U.ravel(),tb]
    opt=minimize(pd.calc,x,jac=True,method='L-BFGS-B',
                 bounds=[(None,None)]*(28*128)+[(-1.5,3.)]*28,
                 options={'maxiter':1800,'maxcor':25,'ftol':2e-12,'gtol':1e-7,'maxls':30})
    val,U,Bw,tb,errs=pd.calc(opt.x,True)
    B=solve_triangular(O,Bw,lower=False)
    print('seed',seed,'combined residual',val,'point residual',errs[:,6].sum()/pd.cnpoint,
          'pooled residual',(errs@pd.wp).sum()/pd.cnpool,'offsets',np.quantile(tb,[0,.5,1]),
          'iterations',opt.nit,'seconds',time.time()-start,flush=True)
    if val<best:
        best=val
        T=pd.save('/work/answer.npz',U,B,tb)
        np.savez('/work/final_decomposition.npz',U=U,B=B,T=T,tb=tb,value=val,
                 errors=errs,Q=Q,R=pd.R,ev=pd.ev,E=pd.E,weights=pd.weights,
                 point_residual=errs[:,6].sum()/pd.cnpoint,
                 pooled_residual=(errs@pd.wp).sum()/pd.cnpool)
print('selected final weight-only objective',best,flush=True)
