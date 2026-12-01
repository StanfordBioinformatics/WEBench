# WHY: Expand the weight-factor state to 38 dimensions and retain the source kernel tensor for algebraic linear-residual recovery.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'; os.environ['OMP_NUM_THREADS']='2'
import numpy as np
w=np.load('/work/source_weights.npz'); sl=np.load('/work/slopes.npz')
m=np.load('/work/meta_final.npz'); pf=np.load('/work/patch_final.npz')
selected=m['selected']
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
            rr=2*r+a-2; cc=2*r+b-1
            if 0<=rr<32: Y[r]=R[rr]
            if 0<=cc<32: X[r]=R[cc]
        S2.append(np.kron(Y,X))
S2=np.array(S2)
take=np.array([(2*r+1)*16+2*col+1 for r in range(8) for col in range(8)])
S3=[]
for a in range(3):
    for b in range(3):
        K=np.zeros((64,256))
        for r in range(8):
            for col in range(8):
                for u in range(2):
                    for v in range(2):
                        rr=2*r+u+2*(a-1); cc=2*col+v+2*(b-1)
                        if 0<=rr<16 and 0<=cc<16: K[r*8+col,rr*16+cc]+=.25
        S3.append(K)
S3=np.array(S3)
W2=w['conv2_w'].reshape(64,32,15); W3=w['conv3_w'][selected].reshape(64,64,9)
T2=(W2.reshape(2048,15)@S2[:,take,:].reshape(15,-1)).reshape(64,32,64,256)
C3=np.einsum('ojk,j,jil->oikl',W3,sl['gate2'],W2,optimize=True)
S32=np.einsum('kap,lpq->klaq',S3,S2,optimize=True)
T3=(C3.reshape(2048,135)@S32.reshape(135,-1)).reshape(64,32,64,256)
raw=np.concatenate([T2,T3])
T=raw.reshape(128,32,64,8,2,8,2).transpose(0,4,6,1,2,3,5).reshape(128,128,64,64).astype(np.float32)
del raw,T2,T3,C3,S32
np.save('/work/kernel_final.npy',T)
hin=np.tile(pf['gamma1'],4).astype(np.float32)
hout=np.linalg.norm(m['readout'],axis=0).astype(np.float32); hout/=np.sqrt(np.mean(hout**2))
Tw=T*hout[:,None,None,None]*hin[None,:,None,None]
del T
total=float(np.sum(Tw.astype(np.float64)**2))
X=Tw.transpose(1,0,2,3).reshape(128,-1)
ev,V=np.linalg.eigh((X@X.T).astype(np.float64)); V=V[:,np.argsort(-ev)]
Vin=V[:,:38].astype(np.float32); del X
C=np.einsum('oipq,ir->orpq',Tw,Vin,optimize=True); del Tw
X=C.reshape(128,-1)
ev,U=np.linalg.eigh((X@X.T).astype(np.float64)); U=U[:,np.argsort(-ev)]
Uout=U[:,:38].astype(np.float32)
core=(Uout.T@X).reshape(38,38,64,64)
np.savez('/work/tucker38.npz',core=core,Rin=Vin.T/hin[None,:],
         Lout=Uout/hout[:,None],total_energy=np.array(total),hout=hout)
print('38-dimensional weighted kernel energy',np.sum(core.astype(np.float64)**2)/total)
