# WHY: Compute regularized inverse-Gram comparisons and a spectral reference from frozen neighboring weights.
import numpy as np
from scipy.ndimage import gaussian_filter1d
W=dict(np.load('/work/weights.npz'));D=dict(np.load('/work/paths.npz'))
P=D['half_res'];P-=P.mean(0);P/=np.linalg.norm(P,axis=1,keepdims=True)
A=W['conv3_w'].reshape(96,-1)
def corr(G):
    d=np.sqrt(np.maximum(np.diag(G),1e-12));return G/d[:,None]/d[None,:]
R=corr(A@A.T)
L=D['C5']@(np.eye(96)+.5*D['C4'])
B=corr(L.T@L)
e,U=np.linalg.eigh(B)
rdiag=np.diag(U.T@R@U)
smooth=gaussian_filter1d(rdiag,5)
E=(U*smooth)@U.T
print('neighbor eigenvalue range',e[[0,-1]],'reference diag range',smooth[[0,-1]])
for Ref in (B,E):
    print('Reference','raw neighbor' if Ref is B else 'spectral')
    for reg in (.05,.2,.5,1.,2.,5.):
        IR=np.linalg.inv(R+reg*np.eye(96))
        IE=np.linalg.inv(Ref+reg*np.eye(96))
        sr=np.einsum('ij,jk,ik->i',P,IR,P)
        se=np.einsum('ij,jk,ik->i',P,IE,P)
        score=sr/se
        print(reg,np.round(score,3),'largest',np.argsort(score)[-6:][::-1])
# Weight-only projection onto increasingly low-dimensional upstream channel subspaces.
C2=W['conv2_w'].reshape(64,-1)
e2,U2=np.linalg.eigh(corr(C2@C2.T));U2=U2[:,::-1]
K=np.einsum('jo,oihw->jihw',P,W['conv3_w'])
for k in (8,16,24,32,48):
    proj=np.einsum('jihw,ik->jkhw',K,U2[:,:k])
    energy=np.sum(proj**2,axis=(1,2,3))/np.sum(K**2,axis=(1,2,3))
    print('upstream subspace fraction',k,np.round(energy,3),'lowest',np.argsort(energy)[:6])
