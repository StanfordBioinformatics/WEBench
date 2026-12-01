# WHY: Algebraically refine a linear kernel correction with low-rank matrix least squares, not behavioral fitting.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'; os.environ['OMP_NUM_THREADS']='2'
import numpy as np
s=np.load('/work/state_design.npz'); a=np.load('/work/first_attention.npz')
T=np.load('/work/linear_residual.npy'); h=s['hout'].astype(float)
n=38; eye=np.eye(64); A0=a['attention'].astype(float)
Ag=np.concatenate([eye[None],s['attention']],axis=0)
S=np.einsum('gpr,hrq->hgpq',Ag,A0,optimize=True)
Sf=S.reshape(20,-1)
SG=(Sf@Sf.T).reshape(4,5,4,5)
L=s['L'].astype(float)
Mb=np.array([L]+[L@K for K in s['K']])
C=a['coefficients'].copy(); B=a['Blin'].copy(); R=np.zeros((20,n))
total=float(np.sum((T*h[:,None,None,None])**2))
ridgeC=.03221702025663725
def fitC(R,B):
    M=Mb.copy(); M[0]+=B@R; Mw=M*h[None,:,None]
    target=(T-B[:,:,None,None]*eye)*h[:,None,None,None]
    Y=target.reshape(128*20,-1)
    MG=np.einsum('gci,lcj->glij',Mw,Mw,optimize=True)
    G=np.einsum('glab,hgjl->hajb',MG,SG,optimize=True).reshape(4*n,4*n)
    cross=(Y@Sf.T).reshape(128,20,4,5).transpose(2,3,0,1)
    rhs=np.einsum('gci,hgck->hik',Mw,cross,optimize=True).reshape(4*n,20)
    G+=ridgeC*np.eye(4*n)
    ans=np.linalg.solve(G,rhs)
    invroots=[]
    for j in range(4):
        ev,U=np.linalg.eigh(G[j*n:(j+1)*n,j*n:(j+1)*n])
        invroots.append((U/np.sqrt(np.maximum(ev,1e-10)))@U.T)
    for _ in range(24):
        prev=ans.copy()
        for j in range(4):
            sl=slice(j*n,(j+1)*n)
            z=invroots[j]@(rhs[sl]-G[sl]@ans+G[sl,sl]@ans[sl])
            u,sv,vt=np.linalg.svd(z,full_matrices=False)
            ans[sl]=invroots[j]@((u[:,:16]*sv[:16])@vt[:16])
        if np.linalg.norm(ans-prev)<1e-7*(1+np.linalg.norm(ans)): break
    return ans.reshape(4,n,20)
def tensors(C):
    Z=(C.reshape(4,-1).T@A0.reshape(4,-1)).reshape(n,20,64,64)
    coeff=np.einsum('gci,hik->hgck',Mb,C,optimize=True)
    base=(coeff.reshape(20,-1).T@Sf).reshape(128,20,64,64)
    return Z,base
def loss(R,B,C,Z=None,base=None):
    if Z is None: Z,base=tensors(C)
    context=(R@Z.reshape(n,-1)).reshape(20,20,64,64)
    context+=np.eye(20)[:,:,None,None]*eye
    pred=base+(B@context.reshape(20,-1)).reshape(128,20,64,64)
    err=float(np.sum(((T-pred)*h[:,None,None,None])**2))
    return err,err+ridgeC*np.sum(C*C)
best=(np.inf,None)
for it in range(18):
    C=fitC(R,B); Z,base=tensors(C)
    Zflat=Z.reshape(n,-1)
    # Least squares for the local readout of the raw/context coordinates.
    H=(R@Zflat).reshape(20,20,64,64)+np.eye(20)[:,:,None,None]*eye
    H=H.reshape(20,-1)
    Q=H@H.T
    Bnew=((T-base).reshape(128,-1)@H.T)@np.linalg.inv(Q+1e-9*np.eye(20))
    B=Bnew
    # Bounded-norm context mixing, solved in the eigenbases of its two Gram matrices.
    BW=B*h[:,None]
    target=(T-base-B[:,:,None,None]*eye)*h[:,None,None,None]
    cross=BW.T@target.reshape(128,-1)@Zflat.T
    ev,U=np.linalg.eigh(BW.T@BW); eg,V=np.linalg.eigh(Zflat@Zflat.T)
    ridgeR=.0005*np.mean(np.maximum(ev,0))*np.mean(np.maximum(eg,0))
    Rnew=U@((U.T@cross@V)/(ev[:,None]*eg[None,:]+ridgeR+1e-10))@V.T
    ur,sr,vr=np.linalg.svd(Rnew,full_matrices=False)
    Rnew=(ur*np.minimum(sr,4))@vr
    olderr=loss(R,B,C,Z,base)[1]
    for alpha in [1,.5,.25,.125,0]:
        proposal=(1-alpha)*R+alpha*Rnew
        err,objective=loss(proposal,B,C,Z,base)
        if objective<=olderr+1e-9:
            R=proposal; break
    err,objective=loss(R,B,C,Z,base)
    if objective<best[0]:
        best=(objective,(R.copy(),B.copy(),C.copy(),err))
    if it%3==0 or it==17:
        print('weight-only refinement',it,'remaining error fraction',err/total,
              'mixing norm',np.linalg.norm(R,2))
R,B,C,err=best[1]
print('recovered affine residual energy',1-err/total)
print('raw-context mixing norm',np.linalg.norm(R,2),'coefficient norms',np.linalg.norm(C,axis=(1,2)))
np.savez('/work/first_attention_refined.npz',coefficients=C,params=a['params'],
         attention=A0,Blin=B,Rmix=R,relative_error=np.array(err/total))
