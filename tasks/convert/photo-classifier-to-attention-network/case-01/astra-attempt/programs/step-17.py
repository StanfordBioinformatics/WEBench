# WHY: Fit a linear weight-kernel residual into the unused attention block; targets are tensor products, not examples or activations.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'; os.environ['OMP_NUM_THREADS']='2'
import numpy as np
from scipy.optimize import minimize
s=np.load('/work/state_design.npz')
Rraw=np.load('/work/linear_residual.npy')
n=38; ident=np.eye(64)
h=s['hout'].astype(float)
R=Rraw*h[:,None,None,None]
central=np.einsum('ckpp->ck',R)/64
Rp=R-central[:,:,None,None]*ident
Y=Rp.reshape(128*20,-1)
energy=float(np.sum(Y*Y)); fullenergy=float(np.sum(R*R))
Ag=np.concatenate([ident[None],s['attention']],axis=0)
L=s['L'].astype(float)
M=np.array([L]+[L@K for K in s['K']])*h[None,:,None]
MG=np.einsum('gci,lcj->glij',M,M,optimize=True)
rr,cc=np.mgrid[:8,:8]; rr=rr.ravel().astype(float); cc=cc.ravel().astype(float)
dr=rr[None,:]-rr[:,None]; dc=cc[None,:]-cc[:,None]
def bases(par,deriv=False):
    arrays=[]; derivatives=[]
    for lr,lc,sr,sc in np.asarray(par).reshape(4,4):
        vr=np.exp(2*lr); vc=np.exp(2*lc); zr=dr-sr; zc=dc-sc
        Q=-.5*(zr*zr/vr+zc*zc/vc); Q-=Q.max(1,keepdims=True)
        A=np.exp(Q); A/=A.sum(1,keepdims=True); arrays.append(A)
        if deriv:
            derivatives.append([A*(f-(A*f).sum(1,keepdims=True))
                                for f in (zr*zr/vr,zc*zc/vc,zr/vr,zc/vc)])
    return np.array(arrays),np.array(derivatives)
def problem(par):
    A,der=bases(par,True)
    S=np.einsum('gpr,hrq->hgpq',Ag,A,optimize=True)
    trace=np.einsum('hgpp->hg',S)/64
    Sp=S-trace[:,:,None,None]*ident
    Sf=Sp.reshape(20,-1)
    SG=(Sf@Sf.T).reshape(4,5,4,5)
    G=np.einsum('glab,hgjl->hajb',MG,SG,optimize=True).reshape(4*n,4*n)
    contracted=(Y@Sf.T).reshape(128,20,4,5).transpose(2,3,0,1)
    B=np.einsum('gci,hgck->hik',M,contracted,optimize=True).reshape(4*n,20)
    return A,der,S,Sp,G,B
start=np.array([[.22,.22,0,0],[.65,.6,.65,0],[.65,.6,0,.65],[1.2,1.2,0,0]])
start[:,:2]=np.log(start[:,:2])
_,_,_,_,G0,_=problem(start.ravel())
ridge=.0005*np.trace(G0)/(4*n)
print('coefficient ridge',ridge)
def coefficients(G,B,ranked):
    G=G+ridge*np.eye(4*n)
    C=np.linalg.solve(G,B)
    if ranked:
        invroots=[]
        for j in range(4):
            ev,V=np.linalg.eigh(G[j*n:(j+1)*n,j*n:(j+1)*n])
            invroots.append((V/np.sqrt(np.maximum(ev,1e-12)))@V.T)
        for _ in range(20):
            old=C.copy()
            for j in range(4):
                sl=slice(j*n,(j+1)*n)
                target=B[sl]-G[sl]@C+G[sl,sl]@C[sl]
                Z=invroots[j]@target
                u,sv,vt=np.linalg.svd(Z,full_matrices=False)
                C[sl]=invroots[j]@((u[:,:16]*sv[:16])@vt[:16])
            if np.linalg.norm(C-old)<1e-7*(1+np.linalg.norm(C)): break
    error=energy-2*np.sum(C*B)+np.sum(C*(G@C))
    return C.reshape(4,n,20),error
def objective(par,ranked):
    A,der,S,Sp,G,B=problem(par)
    C,error=coefficients(G,B,ranked)
    D=np.einsum('gci,hik->hgck',M,C,optimize=True).reshape(20,-1)
    Sf=Sp.reshape(20,-1)
    gradS=2*((D@D.T)@Sf-D@Y)
    gradS=gradS.reshape(4,5,64,64)
    gradS-=np.einsum('hgpp->hg',gradS)[:,:,None,None]*ident/64
    gradA=np.einsum('grp,hgpq->hrq',Ag,gradS,optimize=True)
    grad=np.einsum('hpq,hdpq->hd',gradA,der).ravel()
    return error/energy,grad/energy
starts=[start.copy(),
        np.array([[.35,.25,0,0],[.7,.7,0,0],[.65,.4,0,.7],[.65,.4,.7,0]])]
starts[1][:,:2]=np.log(starts[1][:,:2])
bounds=[(-1.7,1.4),(-1.7,1.4),(-2,2),(-2,2)]*4
solutions=[]
for i,p in enumerate(starts):
    opt=minimize(lambda x:objective(x,False),p.ravel(),jac=True,method='L-BFGS-B',
                 bounds=bounds,options={'maxiter':110,'ftol':1e-10,'gtol':1e-6})
    opt=minimize(lambda x:objective(x,True),opt.x,jac=True,method='L-BFGS-B',
                 bounds=bounds,options={'maxiter':70,'ftol':1e-10,'gtol':2e-6})
    print('linear residual fit',i,opt.fun,opt.nit)
    solutions.append(opt)
best=min(solutions,key=lambda x:x.fun)
A,der,S,Sp,G,B=problem(best.x)
C,error=coefficients(G,B,True)
Mraw=np.array([L]+[L@K for K in s['K']])
tr=np.einsum('hgpp->hg',S)/64
Blin=np.einsum('ckpp->ck',Rraw)/64-np.einsum('gci,hik,hg->ck',Mraw,C,tr,optimize=True)
dataerror=error-ridge*np.sum(C*C)
params=best.x.reshape(4,4).copy(); params[:,:2]=np.exp(params[:,:2])
print('recovered fraction of discarded affine-kernel energy',1-dataerror/fullenergy)
print('head coefficient norms',np.linalg.norm(C,axis=(1,2)))
print('local skip norm',np.linalg.norm(Blin))
print('first-block kernels',params)
np.savez('/work/first_attention.npz',coefficients=C,params=params,attention=A,Blin=Blin,
         relative_error=np.array(dataerror/fullenergy))
