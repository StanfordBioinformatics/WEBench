# WHY: Rebuild the algebraic conversion using finite-grid centering and fixed rectifier formulas; no inputs are evaluated.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'; os.environ['OMP_NUM_THREADS']='2'
import numpy as np
from scipy.optimize import lsq_linear
w=np.load('/work/source_weights.npz'); c=np.load('/work/centers_finite.npz'); sl=np.load('/work/slopes.npz')
damping=np.pi/(2*(np.pi-1))
# Patch metric and patch-filter decomposition.
fr=np.array([np.mean((np.arange(32)*2+k-1>=0)&(np.arange(32)*2+k-1<64)) for k in range(3)])
fc=np.array([np.mean((np.arange(32)*2+k-2>=0)&(np.arange(32)*2+k-2<64)) for k in range(5)])
A1=np.einsum('oijk,j,k->oi',w['conv1_w'],fr,fc)
color=np.linalg.lstsq(A1,-w['conv1_b'],rcond=None)[0]
mu1=w['conv1_w'].sum((2,3))@color+w['conv1_b']
gamma1=np.maximum(.1,np.sqrt(2*np.pi)*(c['c1']-.5*mu1))
cb=np.array([[1,1,1],[1,-1,0],[1,1,-2]],float); cb/=np.linalg.norm(cb,axis=1)[:,None]
lengths=[0,.5,1,2,4,8,16,32]
xy=np.stack(np.mgrid[:3,:5],axis=-1).reshape(-1,2)
dist=((xy[:,None]-xy[None,:])**2).sum(-1)
Fsmall=w['conv1_w'].reshape(32,45)
bases=[]
for u in cb:
    for length in lengths:
        K=np.eye(15) if length==0 else np.exp(-dist/(2*length*length))
        bases.append(np.kron(np.outer(u,u),K))
B=np.stack([np.einsum('ij,jk,ik->i',Fsmall,S,Fsmall) for S in bases],axis=1)
target=gamma1**2
coef=lsq_linear(np.vstack([B/target[:,None],.01*np.eye(24)]),
               np.r_[np.ones(32),np.zeros(24)],bounds=(0,np.inf),tol=1e-12).x
xy=np.stack(np.mgrid[:8,:8],axis=-1).reshape(-1,2)
dist=((xy[:,None]-xy[None,:])**2).sum(-1)
S=np.eye(192)*1e-5
for k,u in enumerate(cb):
    for j,length in enumerate(lengths):
        K=np.eye(64) if length==0 else np.exp(-dist/(2*length*length))
        S+=coef[k*8+j]*np.kron(np.outer(u,u),K)
F=np.zeros((128,192))
for s,(r,col) in enumerate([(2,2),(2,5),(5,2),(5,5)]):
    for out in range(32): F[s*32+out].reshape(3,8,8)[:,r-1:r+2,col-2:col+3]=w['conv1_w'][out]
ev,V=np.linalg.eigh(S); Sh=(V*np.sqrt(ev))@V.T; Si=(V/np.sqrt(ev))@V.T
importance=np.tile(1/gamma1,4)
U,s,Vt=np.linalg.svd((F*importance[:,None])@Sh,full_matrices=False)
E=Vt[:20]@Si
A=(U[:,:20]*s[:20])/importance[:,None]
fullvar=np.einsum('ij,jk,ik->i',F,S,F); lowvar=np.sum(A*A,axis=1)
gain=np.sqrt(fullvar/np.maximum(lowvar,1e-12))
A*=gain[:,None]
np.savez('/work/patch_final.npz',E=E,A=A,F=F,color=color,cov=S,gamma1=gamma1,gain=gain)
print('patch rank-20 energy',np.sum(s[:20]**2)/np.sum(s*s),'norm-restoration range',gain.min(),gain.max())
# Weight-space spatial operators.
def shifts(n,kh,kw,dh=1,dw=1):
    ans=[]
    for a in range(kh):
        for b in range(kw):
            M=np.zeros((n*n,n*n))
            for r in range(n):
                for col in range(n):
                    rr=r+(a-kh//2)*dh; cc=col+(b-kw//2)*dw
                    if 0<=rr<n and 0<=cc<n: M[r*n+col,rr*n+cc]=1
            ans.append(M)
    return np.array(ans)
def back(R,W,S):
    return np.einsum('cop,oik,kpq->ciq',R,W.reshape(W.shape[0],W.shape[1],-1),S,optimize=True)
H6=((np.eye(8)-np.ones((8,8))/8)@w['fc2_w']*sl['headgate'])@w['fc1_w']
R6=np.repeat(H6[:,:,None]/64,64,axis=2)
R5=back(R6*sl['gate6'][None,:,None],w['conv6_w'],shifts(8,7,1))
R4=back(R5*sl['gate5'][None,:,None],w['conv5_w'],shifts(8,1,7))
W4=np.zeros((96,96,3,3))
for g in range(4): W4[g*24:(g+1)*24,g*24:(g+1)*24]=w['conv4_w'][g*24:(g+1)*24]
Rg=R4*sl['gate4'][None,:,None]
R3=Rg+back(Rg,W4,shifts(8,3,3))
H3=R3.sum(2)
pool=np.zeros((64,256))
for r in range(8):
    for col in range(8):
        for a in range(2):
            for b in range(2): pool[r*8+col,(2*r+a)*16+2*col+b]=.25
R2=back((R3@pool)*sl['gate3'][None,:,None],w['conv3_w'],shifts(16,3,3,2,2))
H2=R2.sum(2)
imp3=np.linalg.norm(H3,axis=0)*c['c3']
selected=np.argsort(-imp3)[:64]
H3s=damping*H3[:,selected]
locations=np.array([8*r+a for r in range(8) for a in (2,5)],float)
R=np.zeros((32,16))
for i,x in enumerate(np.arange(32)*2):
    if x<=locations[0]: R[i,0]=1
    elif x>=locations[-1]: R[i,-1]=1
    else:
        j=np.searchsorted(locations,x)-1; f=(x-locations[j])/(locations[j+1]-locations[j])
        R[i,j]=1-f; R[i,j+1]=f
S2=[]
for a in range(5):
    for b in range(3):
        Y=np.zeros((16,16)); X=np.zeros((16,16))
        for r in range(16):
            rr=2*r+a-2
            if 0<=rr<32: Y[r]=R[rr]
            cc=2*r+b-1
            if 0<=cc<32: X[r]=R[cc]
        S2.append(np.kron(Y,X))
S2=np.array(S2)
take=np.array([(2*r+1)*16+2*col+1 for r in range(8) for col in range(8)])
S2take=S2[:,take,:]
S3=pool[None,:,:]@shifts(16,3,3,2,2)
W2=w['conv2_w'].reshape(64,32,15)
W3=w['conv3_w'][selected].reshape(64,64,9)
T2=(W2.reshape(2048,15)@S2take.reshape(15,-1)).reshape(64,32,64,256)
C3=np.einsum('ojk,j,jil->oikl',W3,sl['gate2'],W2,optimize=True)
S32=np.einsum('kap,lpq->klaq',S3,S2,optimize=True)
T3=(C3.reshape(2048,135)@S32.reshape(135,-1)).reshape(64,32,64,256)
bias2=w['conv2_b'][:,None]+np.einsum('oipq,i->op',T2,c['c1'],optimize=True)
bias3=w['conv3_b'][selected,None]+np.einsum('oik,kpq,i->op',W3,S3,c['c2'],optimize=True)
bias3+=.9*c['c3'][selected,None]
raw=np.concatenate([T2,T3])
T=raw.reshape(128,32,64,8,2,8,2).transpose(0,4,6,1,2,3,5).reshape(128,128,64,64).astype(np.float32)
del raw,T2,T3,C3,S32
readout=np.concatenate([H2,H3s],axis=1)
hin=np.tile(gamma1,4).astype(np.float32)
hout=np.linalg.norm(readout,axis=0).astype(np.float32); hout/=np.sqrt(np.mean(hout*hout))
Tw=T*hout[:,None,None,None]*hin[None,:,None,None]
del T
total=float(np.sum(Tw.astype(np.float64)**2))
X=Tw.transpose(1,0,2,3).reshape(128,-1)
ev,V=np.linalg.eigh((X@X.T).astype(np.float64)); ix=np.argsort(-ev); ev=ev[ix]; V=V[:,ix]
Vin=V[:,:31].astype(np.float32)
del X
C=np.einsum('oipq,ir->orpq',Tw,Vin,optimize=True)
del Tw
X=C.reshape(128,-1)
ev2,U=np.linalg.eigh((X@X.T).astype(np.float64)); ix=np.argsort(-ev2); ev2=ev2[ix]; U=U[:,ix]
Uout=U[:,:31].astype(np.float32)
core=(Uout.T@X).reshape(31,31,64,64)
np.savez('/work/tucker_final.npz',core=core,Rin=Vin.T/hin[None,:],Lout=Uout/hout[:,None],total_energy=np.array(total))
np.savez('/work/meta_final.npz',bias=np.concatenate([bias2,bias3]),
         readout=readout,centers=np.r_[c['c2'],c['c3'][selected]],
         selected=selected,damping=np.array(damping),gate3=sl['gate3'][selected])
print('third-layer influence retained',np.sum(imp3[selected]**2)/np.sum(imp3**2))
print('combined channel-factor energy',np.sum(core.astype(np.float64)**2)/total)
print('correction damping',damping)
