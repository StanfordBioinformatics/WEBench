# WHY: Analyze weight-to-bias centering relations and class alignment of their residuals.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load('/work/weights.npz')
def ks(name,size=None,dilation=1):
    a=z[name]
    if size is None:return a.sum((2,3))
    kh,kw=a.shape[2:]
    fy=1-np.abs(np.arange(kh)-kh//2)*dilation/size
    fx=1-np.abs(np.arange(kw)-kw//2)*dilation/size
    return np.einsum('oihw,h,w->oi',a,fy,fx)
for l,n,d in [(2,32,1),(3,16,2),(4,8,1),(5,8,1),(6,8,1)]:
    A=ks('conv%d_w'%l,n,d); b=z['conv%d_b'%l]
    X=np.stack([np.ones(len(b)),A.sum(1)],axis=1)
    beta=np.linalg.lstsq(X,b,rcond=None)[0]
    print("layer",l,"intercept",round(beta[0],4),"centering scalar",round(-beta[1],4),
          "bias/kernel-sum correlation",round(np.corrcoef(b,A.sum(1))[0,1],4),
          "residual std",round(np.std(b-X@beta),4))
F=z['fc2_w']-z['fc2_w'].mean(0)
D=F@z['fc1_w']@ks('conv6_w',8)@ks('conv5_w',8)
D/=np.linalg.norm(D,axis=1,keepdims=True)
A4=ks('conv4_w',8)
K=np.zeros((96,96))
for g in range(4):K[24*g:24*g+24,24*g:24*g+24]=A4[24*g:24*g+24]
b4=z['conv4_b']
print("scalar centering residual projections")
for m in [0,.25,.5,.75,1,1.25,1.5]:
    r=b4+m*K.sum(1)
    print(m,np.round(D@r,3),"lowest",np.argsort(D@r)[:5])
A=ks('conv5_w',8); b=z['conv5_b']
s=np.linalg.svd(A,compute_uv=False)
print("conv5 singular values range",s[[0,24,48,72,95]])
mu0=-np.linalg.lstsq(np.stack([np.ones(128),A.sum(1)],1),b,rcond=None)[0][1]
for lam in [.01,.1,1,10]:
    m=lsq_linear(np.vstack([A,np.eye(96)*np.sqrt(lam)]),
                 np.r_[-b,np.full(96,mu0)*np.sqrt(lam)],bounds=(0,5)).x
    print("ridge",lam,"mu0",mu0,"mean,std,range",np.round([m.mean(),m.std(),m.min(),m.max()],3))
    for scale in [.5,.75,1]:
        r=b4+K@(scale*m)
        print(" scale",scale,"projections",np.round(D@r,3),"lowest",np.argsort(D@r)[:5])
np.savez('/work/centering.npz',D=D,K=K,mu0=mu0,A5=A)
