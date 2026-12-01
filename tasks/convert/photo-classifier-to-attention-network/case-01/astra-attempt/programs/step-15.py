# WHY: Factor the 38-channel composed weight operator into four rank-16 attention heads.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'; os.environ['OMP_NUM_THREADS']='2'
import numpy as np
from scipy.optimize import minimize
z=np.load('/work/tucker38.npz'); previous=np.load('/work/factors_final.npz')
n=38; Y=z['core'].astype(float).reshape(n*n,-1); energy=np.sum(Y*Y)
rr,cc=np.mgrid[:8,:8]; rr=rr.ravel().astype(float); cc=cc.ravel().astype(float)
dr=rr[None,:]-rr[:,None]; dc=cc[None,:]-cc[:,None]
def basis(par,derivatives=False):
    arr=[np.eye(64).ravel()]; der=[]
    for lr,lc,sr,sc in np.asarray(par).reshape(4,4):
        vr=np.exp(2*lr); vc=np.exp(2*lc); zr=dr-sr; zc=dc-sc
        Q=-.5*(zr*zr/vr+zc*zc/vc); Q-=Q.max(1,keepdims=True)
        A=np.exp(Q); A/=A.sum(1,keepdims=True); arr.append(A.ravel())
        if derivatives:
            der.append([(A*(f-(A*f).sum(1,keepdims=True))).ravel()
                        for f in (zr*zr/vr,zc*zc/vc,zr/vr,zc/vc)])
    return np.array(arr),np.array(der)
def fit(A,ranked):
    G=A@A.T+1e-11*np.eye(5); B=Y@A.T; D=np.linalg.solve(G,B.T).T
    if ranked:
        for _ in range(24):
            prev=D.copy()
            for h in (1,2,3,4,0):
                M=(B[:,h]-D@G[:,h]+D[:,h]*G[h,h])/G[h,h]
                if h:
                    u,s,v=np.linalg.svd(M.reshape(n,n),full_matrices=False)
                    M=((u[:,:16]*s[:16])@v[:16]).ravel()
                D[:,h]=M
            if np.linalg.norm(D-prev)<1e-8*(1+np.linalg.norm(D)): break
    error=energy-2*np.sum(D*B)+np.sum((D.T@D)*G)
    return D,error
def obj(par,ranked):
    A,der=basis(par,True); D,error=fit(A,ranked)
    ga=2*((D.T@D)@A-D.T@Y)
    gp=np.array([ga[h+1]@der[h].T for h in range(4)]).ravel()
    return error/energy,gp/energy
starts=[previous['params'].copy(),
        np.array([[.7,.6,-.45,-.45],[.7,.6,-.45,.45],[.7,.6,.45,-.45],[.7,.6,.45,.45]])]
bounds=[(-1.7,1.5),(-1.7,1.5),(-2,2),(-2,2)]*4
results=[]
for i,p in enumerate(starts):
    p[:,:2]=np.log(p[:,:2])
    res=minimize(lambda x:obj(x,False),p.ravel(),jac=True,method='L-BFGS-B',
                 bounds=bounds,options={'maxiter':180,'ftol':1e-11})
    res=minimize(lambda x:obj(x,True),res.x,jac=True,method='L-BFGS-B',
                 bounds=bounds,options={'maxiter':120,'ftol':1e-11})
    print('spatial fit',i,res.fun); results.append(res)
best=min(results,key=lambda x:x.fun); A,_=basis(best.x); D,error=fit(A,True)
par=best.x.reshape(4,4).copy(); par[:,:2]=np.exp(par[:,:2])
np.savez('/work/factors38.npz',Rin=z['Rin'],Lout=z['Lout'],hout=z['hout'],
         coefficients=D.T.reshape(5,n,n),params=par,attention=A.reshape(5,64,64))
print('spatial retained energy',1-error/energy)
print('overall retained weighted kernel energy',(energy-error)/float(z['total_energy']))
print('kernels',par)
