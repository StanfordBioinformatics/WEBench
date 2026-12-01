# WHY: Construct affine kernel products and readout tensors algebraically; this does not evaluate a network on inputs.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import numpy as np
from scipy import sparse
w=np.load('/work/source_weights.npz'); c=np.load('/work/centers.npz'); d=np.load('/work/derived.npz')
# Spatial matrices for cross-correlation on an explicitly specified grid.
def shifts(n,kh,kw,dh=1,dw=1):
    ans=[]
    for a in range(kh):
        for b in range(kw):
            mat=np.zeros((n*n,n*n))
            for r in range(n):
                for s in range(n):
                    rr=r+(a-kh//2)*dh; ss=s+(b-kw//2)*dw
                    if 0<=rr<n and 0<=ss<n: mat[r*n+s,rr*n+ss]=1
            ans.append(mat)
    return np.array(ans)
def back(R,weights,S):
    # R [class,out_channel,out_position]; result [class,in_channel,in_position].
    flat=weights.reshape(weights.shape[0],weights.shape[1],-1)
    return np.einsum('cop,oik,kpq->ciq',R,flat,S,optimize=True)
contrast=np.eye(8)-np.ones((8,8))/8
H6=(contrast@w['fc2_w']*d['headgate'])@w['fc1_w']
R6=np.repeat(H6[:,:,None]/64,64,axis=2)
R5=back(.5*R6,w['conv6_w'],shifts(8,7,1))
R4=back(.5*R5,w['conv5_w'],shifts(8,1,7))
W4=np.zeros((96,96,3,3))
for g in range(4): W4[g*24:(g+1)*24,g*24:(g+1)*24]=w['conv4_w'][g*24:(g+1)*24]
R3=.85*R4+back(.85*R4,W4,shifts(8,3,3))
H3=R3.sum(2)
pool=np.zeros((64,256))
for r in range(8):
    for s in range(8):
        for a in range(2):
            for b in range(2): pool[r*8+s,(2*r+a)*16+2*s+b]=.25
R3up=R3@pool
R2=back(.82*R3up,w['conv3_w'],shifts(16,3,3,2,2))
H2=R2.sum(2)
importance3=np.linalg.norm(H3,axis=0)*c['c3']
selected=np.argsort(-importance3)[:64]
print('third-layer channels',selected)
print('third-layer retained influence energy',np.sum(importance3[selected]**2)/np.sum(importance3**2))
# Interpolation from four conv1 samples per input patch to the source conv1 grid.
locations=np.array([8*r+a for r in range(8) for a in (2,5)],float)
R=np.zeros((32,16))
for i,x in enumerate(np.arange(32)*2):
    if x<=locations[0]: R[i,0]=1
    elif x>=locations[-1]: R[i,-1]=1
    else:
        j=np.searchsorted(locations,x)-1
        f=(x-locations[j])/(locations[j+1]-locations[j])
        R[i,j]=1-f; R[i,j+1]=f
S2=[]
for a in range(5):
    for b in range(3):
        Y=np.zeros((16,16)); X=np.zeros((16,16))
        for r in range(16):
            rr=2*r+a-2
            if 0<=rr<32: Y[r]=R[rr]
            ss=2*r+b-1
            if 0<=ss<32: X[r]=R[ss]
        S2.append(np.kron(Y,X))
S2=np.array(S2)
take=np.array([(2*r+1)*16+2*s+1 for r in range(8) for s in range(8)])
S2take=S2[:,take,:]
S3=np.einsum('ap,kpq->kaq',pool,shifts(16,3,3,2,2),optimize=True)
W2=w['conv2_w'].reshape(64,32,15)
W3=w['conv3_w'][selected].reshape(64,64,9)
T2=(W2.reshape(64*32,15)@S2take.reshape(15,-1)).reshape(64,32,64,256)
# Compose linear kernels across the one deliberately affine-replaced ReLU.
C3=.5*np.einsum('ojk,jil->oikl',W3,W2,optimize=True)
S32=np.einsum('kap,lpq->klaq',S3,S2,optimize=True)
T3=(C3.reshape(64*32,135)@S32.reshape(135,-1)).reshape(64,32,64,256)
bias2=w['conv2_b'][:,None]+np.einsum('oipq,i->op',T2,c['c1'],optimize=True)
bias3=w['conv3_b'][selected,None]+np.einsum('oik,kpq,i->op',W3,S3,c['c2'],optimize=True)
bias3+=.9*c['c3'][selected,None]
raw=np.concatenate([T2,T3],axis=0)
T=raw.reshape(128,32,64,8,2,8,2).transpose(0,4,6,1,2,3,5).reshape(128,128,64,64)
np.save('/work/kernel_tensor.npy',T.astype(np.float32))
np.savez('/work/operator_meta.npz',H2=H2,H3=H3[:,selected],selected=selected,
         bias=np.concatenate([bias2,bias3]),centers=np.r_[c['c2'],c['c3'][selected]],
         source_scales=np.r_[c['c2']*np.sqrt(2*np.pi),c['c3'][selected]/.85],
         output_weights=np.concatenate([H2,H3[:,selected]],axis=1))
print('kernel tensor',T.shape,'norm',np.linalg.norm(T))
print('readout norms',np.linalg.norm(H2),np.linalg.norm(H3[:,selected]))
