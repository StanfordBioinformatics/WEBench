# WHY: Optimize positional attention parameters only against a composed weight tensor, never network outputs.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'; os.environ['OMP_NUM_THREADS']='2'
import numpy as np
from scipy.optimize import minimize
z=np.load('/work/tucker.npz')
# Reproject the 32-dimensional core to 31 dimensions on each channel axis.
C=z['core'][:,:31].astype(np.float64)
X=C.reshape(32,-1)
ev,U=np.linalg.eigh(X@X.T); U=U[:,np.argsort(-ev)[:31]]
core=(U.T@X).reshape(31,31,64,64)
Rin=z['Rin'][:31].astype(np.float64)
Lout=z['Lout'].astype(np.float64)@U
Y=core.reshape(31*31,-1)
energy=np.sum(Y*Y)
rr,cc=np.mgrid[:8,:8]
xy=np.c_[rr.ravel(),cc.ravel()].astype(float)
dr=xy[None,:,0]-xy[:,None,0]
dc=xy[None,:,1]-xy[:,None,1]
eye=np.eye(64).ravel()
def bases(par, deriv=False):
    par=np.asarray(par).reshape(4,4)
    arr=[eye]; ders=[]
    for lr,lc,sr,sc in par:
        vr=np.exp(2*lr); vc=np.exp(2*lc)
        zr=dr-sr; zc=dc-sc
        logits=-.5*(zr*zr/vr+zc*zc/vc)
        logits-=logits.max(1,keepdims=True)
        A=np.exp(logits); A/=A.sum(1,keepdims=True)
        arr.append(A.ravel())
        if deriv:
            ds=[]
            for f in [zr*zr/vr,zc*zc/vc,zr/vr,zc/vc]:
                ds.append((A*(f-(A*f).sum(1,keepdims=True))).ravel())
            ders.append(ds)
    return np.array(arr),np.array(ders)
def coefficients(A,ranked=False):
    gram=A@A.T+1e-11*np.eye(5)
    cross=Y@A.T
    D=np.linalg.solve(gram,cross.T).T
    if ranked:
        for _ in range(16):
            old=D.copy()
            for h in [1,2,3,4,0]:
                mat=(cross[:,h]-D@gram[:,h]+D[:,h]*gram[h,h])/gram[h,h]
                if h:
                    u,s,v=np.linalg.svd(mat.reshape(31,31),full_matrices=False)
                    mat=((u[:,:16]*s[:16])@v[:16]).ravel()
                D[:,h]=mat
            if np.linalg.norm(D-old)<1e-7*(1+np.linalg.norm(D)): break
    err=energy-2*np.sum(D*cross)+np.sum((D.T@D)*gram)
    return D,err
def obj(par,ranked=False):
    A,der=bases(par,True); D,err=coefficients(A,ranked)
    gradA=2*((D.T@D)@A-D.T@Y)
    grad=np.array([gradA[h+1]@der[h].T for h in range(4)]).ravel()
    return err/energy,grad/energy
starts=[
    np.array([[.45,.32,0,0],[1.1,1.1,0,0],[.8,.7,.6,0],[.8,.7,0,.6]]),
    np.array([[.7,.6,-.45,-.45],[.7,.6,-.45,.45],[.7,.6,.45,-.45],[.7,.6,.45,.45]]),
    np.array([[.35,.35,0,0],[.75,.6,.55,0],[.75,.6,0,.55],[1.4,1.4,0,0]])
]
bounds=[(-1.7,1.5),(-1.7,1.5),(-2,2),(-2,2)]*4
results=[]
for k,start in enumerate(starts):
    start[:,:2]=np.log(start[:,:2])
    res=minimize(lambda p:obj(p,False),start.ravel(),jac=True,method='L-BFGS-B',
                 bounds=bounds,options={'maxiter':180,'ftol':1e-11,'gtol':1e-7})
    print('full-rank spatial fit',k,res.fun,res.nit)
    ranked=minimize(lambda p:obj(p,True),res.x,jac=True,method='L-BFGS-B',
                    bounds=bounds,options={'maxiter':100,'ftol':1e-10,'gtol':2e-6})
    print('rank-16 spatial fit',k,ranked.fun,ranked.nit)
    results.append(ranked)
best=min(results,key=lambda r:r.fun)
A,_=bases(best.x); D,err=coefficients(A,True)
p=best.x.reshape(4,4).copy(); p[:,:2]=np.exp(p[:,:2])
print('selected kernels [sigma_r,sigma_c,shift_r,shift_c]\n',p)
print('spatial retained energy',1-err/energy)
print('overall weighted kernel retained energy',(energy-err)/float(z['total_energy']))
D=D.T.reshape(5,31,31)
print('local coefficient singular values',np.linalg.svd(D[0],compute_uv=False))
np.savez('/work/attention_factors.npz',core=core,Rin=Rin,Lout=Lout,
         coefficients=D,params=p,attention=A.reshape(5,64,64),
         spatial_error=np.array(err/energy))
