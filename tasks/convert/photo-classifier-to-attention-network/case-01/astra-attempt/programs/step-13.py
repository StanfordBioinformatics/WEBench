# WHY: Fit only weight-derived spatial kernels and bias tensors; no network behavior is used.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'; os.environ['OMP_NUM_THREADS']='2'
import numpy as np
from scipy.optimize import minimize
z=np.load('/work/tucker_final.npz'); old=np.load('/work/attention_factors.npz')
core=z['core'].astype(np.float64); n=31
Y=core.reshape(n*n,-1); energy=np.sum(Y*Y)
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
                mat=(B[:,h]-D@G[:,h]+D[:,h]*G[h,h])/G[h,h]
                if h:
                    u,s,v=np.linalg.svd(mat.reshape(n,n),full_matrices=False)
                    mat=((u[:,:16]*s[:16])@v[:16]).ravel()
                D[:,h]=mat
            if np.linalg.norm(D-prev)<1e-8*(1+np.linalg.norm(D)): break
    error=energy-2*np.sum(D*B)+np.sum((D.T@D)*G)
    return D,error
def objective(par,ranked):
    A,der=basis(par,True); D,error=fit(A,ranked)
    ga=2*((D.T@D)@A-D.T@Y)
    gp=np.array([ga[h+1]@der[h].T for h in range(4)]).ravel()
    return error/energy,gp/energy
starts=[old['params'].copy(),
        np.array([[.7,.6,-.45,-.45],[.7,.6,-.45,.45],[.7,.6,.45,-.45],[.7,.6,.45,.45]]),
        np.array([[.45,.32,0,0],[1.1,1.1,0,0],[.8,.7,.6,0],[.8,.7,0,.6]])]
bounds=[(-1.7,1.5),(-1.7,1.5),(-2,2),(-2,2)]*4
out=[]
for k,p in enumerate(starts):
    p[:,:2]=np.log(p[:,:2])
    q=minimize(lambda x:objective(x,False),p.ravel(),jac=True,method='L-BFGS-B',
               bounds=bounds,options={'maxiter':180,'ftol':1e-11})
    q=minimize(lambda x:objective(x,True),q.x,jac=True,method='L-BFGS-B',
               bounds=bounds,options={'maxiter':120,'ftol':1e-11})
    print('weight-only spatial fit',k,q.fun)
    out.append(q)
best=min(out,key=lambda x:x.fun)
A,_=basis(best.x); D,error=fit(A,True)
par=best.x.reshape(4,4).copy(); par[:,:2]=np.exp(par[:,:2])
np.savez('/work/factors_final.npz',Rin=z['Rin'],Lout=z['Lout'],
         coefficients=D.T.reshape(5,n,n),params=par,attention=A.reshape(5,64,64))
print('selected spatial parameters',par)
print('spatial retained energy',1-error/energy)
print('total retained weighted kernel energy',(energy-error)/float(z['total_energy']))
m=np.load('/work/meta_final.npz')
r=rr-3.5; c=cc-3.5
Bpos=np.c_[np.ones(64),r,c,r*r-5.25,c*c-5.25]
coef=np.linalg.lstsq(Bpos,m['bias'].T,rcond=None)[0]
res=m['bias'].T-Bpos@coef
print('bias tensor RMS',np.sqrt(np.mean(m['bias']**2)),
      'quadratic-position residual RMS',np.sqrt(np.mean(res**2)))
np.savez('/work/position_bias_fit.npz',Bpos=Bpos,coef=coef,residual=res)
