# WHY: Solve linear systems between convolution weights and folded biases, and inspect low-frequency kernel structure.
import numpy as np
from scipy.optimize import lsq_linear
W=np.load('/work/source_weights.npz')
def expand4(a):
    z=np.zeros((96,96,3,3))
    for g in range(4): z[g*24:(g+1)*24,g*24:(g+1)*24]=a[g*24:(g+1)*24]
    return z
def boundary_dc(a,n,stride=1,dilation=1):
    kh,kw=a.shape[-2:]; ph=(kh//2)*dilation; pw=(kw//2)*dilation
    out=(n+2*ph-dilation*(kh-1)-1)//stride+1
    yh=np.array([np.mean((np.arange(out)*stride-ph+i*dilation>=0)&
                         (np.arange(out)*stride-ph+i*dilation<n)) for i in range(kh)])
    outw=(n+2*pw-dilation*(kw-1)-1)//stride+1
    xw=np.array([np.mean((np.arange(outw)*stride-pw+i*dilation>=0)&
                         (np.arange(outw)*stride-pw+i*dilation<n)) for i in range(kw)])
    return np.einsum('oihw,h,w->oi',a,yh,xw)
centers={}
for l,n,s,d in [(2,32,2,1),(3,16,1,2),(4,8,1,1),(5,8,1,1),(6,8,1,1)]:
    a=W[f'conv{l}_w']; b=W[f'conv{l}_b']
    if l==4:a=expand4(a)
    A=boundary_dc(a,n,s,d)
    u,sv,vt=np.linalg.svd(A,full_matrices=False)
    print('\nLayer',l,'DC singular values',np.round(sv[:12],3))
    for lam in [0,.01,.1,1.]:
        scale=np.linalg.norm(A)/np.sqrt(A.shape[1])
        prior=1.0 if l in [4,5] else .4
        B=np.vstack([A, np.eye(A.shape[1])*np.sqrt(lam)*scale])
        y=np.r_[-b,np.full(A.shape[1],prior*np.sqrt(lam)*scale)]
        mu=lsq_linear(B,y,bounds=(0,np.inf),tol=1e-10).x
        print('ridge',lam,'relative residual',round(np.linalg.norm(A@mu+b)/np.linalg.norm(b),4),
              'center quantiles',np.round(np.quantile(mu,[0,.1,.25,.5,.75,.9,1]),3))
        if lam==.1:centers[f'c{l-1}']=mu
    Z=np.column_stack([A,b])
    Z/=np.linalg.norm(Z,axis=1)[:,None]
    C=Z@Z.T;np.fill_diagonal(C,-1)
    print('DC+b nearest cosines',np.round(np.quantile(C.max(axis=1),[0,.25,.5,.75,1]),3))
np.savez('/work/weight_centers.npz',**centers)
a=W['conv1_w']
p=np.zeros((32,3,3,3))
for y in range(3):
    for x in range(5):
        p[:,:,((y-1)+2)//2,((x-2)+2)//2]+=a[:,:,y,x]
Z=p.reshape(32,-1)
s=np.linalg.svd(Z,compute_uv=False)
print('\nStem projected energy',np.round(np.cumsum(s*s)[:20]/np.sum(s*s),3))
Z/=np.linalg.norm(Z,axis=1)[:,None]; C=Z@Z.T;np.fill_diagonal(C,-1)
print('Projected stem nearest cosine',np.round(C.max(axis=1),3))
