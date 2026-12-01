# WHY: Build pooled convolution parameter tensors by shifting kernels algebraically, without applying them to inputs.
import numpy as np
from scipy.special import ndtr
from math import factorial
Z=np.load('/work/source.npz')
gam=Z['bn6_gamma']; bet=Z['bn6_beta']
A=Z['conv6_w']*(gam/np.sqrt(Z['bn6_var']+1e-5))[:,None,None,None]
a=A[:,:,:,0]
# Each row below is a shifted kernel, not a feature map.
K=np.zeros((8,128,128,8))
for y in range(8):
    for t in range(7):
        pos=y+t-3
        if 0<=pos<8:
            K[y,:,:,pos]=a[:,:,t]
K=K.reshape(8,128,-1)
row_scale=np.sqrt(np.mean(np.sum(K*K,axis=2),axis=0))
K=K/row_scale[None,:,None]
G=np.empty((8,8,128,128))
for y in range(8):
    for z in range(8):
        G[y,z]=K[y]@K[z].T
G0=sum(G[y,y] for y in range(8))/8
X=np.linalg.cholesky(G0)
Xi=np.linalg.inv(X)
P=np.einsum('ij,abjk,lk->abil',Xi,G,Xi,optimize=True).reshape(64,128,128)
print('canonical metric error',np.linalg.norm(sum(P[y*8+y] for y in range(8))/8-np.eye(128)))
t=bet/gam
phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
p=ndtr(t)
H=np.zeros((7,128))
H[0]=phi+t*p
H[1]=p
for n in range(2,7):
    from scipy.special import eval_hermitenorm
    H[n]=((-1)**n)*phi*eval_hermitenorm(n-2,t)/factorial(n)
F=Z['fc1_w']
for n in range(1,7):
    Hn=F*(gam*H[n])[None,:]
    Q=np.mean(G.reshape(64,128,128)**n,axis=0)
    E=Hn@Q@Hn.T
    eig=np.maximum(np.linalg.eigvalsh(E)[::-1],0)
    print('pooled tensor order',n,'factorial-weighted norm',factorial(n)*np.trace(E),
          'output rank12 fraction',eig[:12].sum()/eig.sum())
gp=np.mean(G,axis=(0,1))
lp=np.linalg.cholesky(gp+1e-12*np.eye(128))
M=F*(gam*p)[None,:]@lp
sv=np.linalg.svd(M,compute_uv=False)
print('pooled linear rank12 energy',np.sum(sv[:12]**2)/np.sum(sv**2))
print('pooled linear top singular values',np.round(sv[:20],4))
np.savez('/work/pooled_weight_geometry.npz',G=G.reshape(64,128,128),G0=G0,X=X,Xi=Xi,P=P,H=H,row_scale=row_scale)
