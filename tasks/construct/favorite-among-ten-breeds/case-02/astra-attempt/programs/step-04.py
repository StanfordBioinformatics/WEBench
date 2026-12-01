# WHY: Build reusable algebraic kernel projections and boundary-aware centering relations; no network is run.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load('/work/source_weights.npz')
code=r'''
import numpy as np
from scipy.optimize import lsq_linear

def stencil(kh,kw,dilation=1):
    return np.array([(dilation*(i-kh//2),dilation*(j-kw//2))
                     for i in range(kh) for j in range(kw)],float)

def smooth_gram(p,q,length=1.5):
    d=((p[:,None,:]-q[None,:,:])**2).sum(-1)
    # A fixed, positive-definite multiscale smoothness norm on spatial kernels.
    return .15*(d<1.e-12)+.55*np.exp(-d/(2*length**2))+.30*np.exp(-d/(2*(3*length)**2))

def project_kernel(w,srcpos,dstpos,length=1.5):
    c=smooth_gram(dstpos,dstpos,length)
    cross=smooth_gram(dstpos,srcpos,length)
    p=np.linalg.solve(c,cross)
    return np.einsum('ois,ts->oit',w.reshape(w.shape[0],w.shape[1],-1),p)

def valid_sum(w,size,dilation=1,groups=1):
    out,inc,kh,kw=w.shape
    k=np.zeros((out,inc*groups))
    for i in range(kh):
        for j in range(kw):
            a=(1-abs(dilation*(i-kh//2))/size)*(1-abs(dilation*(j-kw//2))/size)
            for g in range(groups):
                sl=slice(g*out//groups,(g+1)*out//groups)
                k[sl,g*inc:(g+1)*inc]+=a*w[sl,:,i,j]
    return k

def centering(k,b,reg=.035):
    scalar=max(.02,float(-k.sum(1)@b/max(k.sum(1)@k.sum(1),1e-15)))
    lam=reg*np.trace(k.T@k)/k.shape[1]
    sol=lsq_linear(np.vstack([k,np.sqrt(lam)*np.eye(k.shape[1])]),
                   np.r_[-b,np.full(k.shape[1],np.sqrt(lam)*scalar)],
                   bounds=(0,np.inf),tol=1e-11).x
    return sol
'''
open('/work/algebra.py','w').write(code)
exec(code)
ks={}
ms={}
for layer,size,dil,groups in [(2,32,1,1),(3,16,2,1),(4,8,1,4),(5,8,1,1),(6,8,1,1)]:
    k=valid_sum(z[f'conv{layer}_w'],size,dil,groups)
    ks[f'k{layer}']=k
    ms[f'm{layer-1}']=centering(k,z[f'conv{layer}_b'])
    r=k@ms[f'm{layer-1}']+z[f'conv{layer}_b']
    print('centering',layer-1,'mean/range',ms[f'm{layer-1}'].mean(),
          np.percentile(ms[f'm{layer-1}'],[0,25,50,75,100]),
          'residual RMS',np.sqrt(np.mean(r*r)))
p1=project_kernel(z['conv1_w'],stencil(3,5),stencil(3,3),1.4).reshape(32,3,3,3)
p2=project_kernel(z['conv2_w'],stencil(5,3),stencil(3,3),1.3).reshape(64,32,3,3)
# Average the four pooling phases as a linear stencil, before an explicit max-pool offset.
pos3=np.concatenate([stencil(3,3,2)+np.array([dy,dx]) for dy in [0,1] for dx in [0,1]])
w3=np.tile(z['conv3_w'].reshape(96,64,9)/4,(1,1,4))
p3=project_kernel(w3,pos3,stencil(3,3),1.25).reshape(96,64,3,3)
a45=.8*ks['k5']@(np.eye(96)+ks['k4'])
b45=z['conv5_b']+ks['k5']@ms['m4']-a45@ms['m3']
np.savez('/work/algebraic_parts.npz',**ks,**ms,p1=p1,p2=p2,p3=p3,a45=a45,b45=b45)
for name,a in [('p1',p1),('p2',p2),('p3',p3),('a45',a45)]:
    x=a.reshape(a.shape[0],-1)
    if name=='p1':
        c=np.kron(np.full((3,3),.8)+np.eye(3)*.2,smooth_gram(stencil(3,3),stencil(3,3),1.4))
        x=x@np.linalg.cholesky(c)
    norm=np.linalg.norm(x,axis=1)
    cos=x@x.T/np.maximum(np.outer(norm,norm),1e-16)
    np.fill_diagonal(cos,-2)
    s=np.linalg.svd(x,compute_uv=False)
    print(name,'nearest cosine',np.round(np.percentile(cos.max(1),[0,25,50,75,100]),3),
          'rank energy',[(r,round(float((s[:r]**2).sum()/(s*s).sum()),3)) for r in [8,16,32,48] if r<=len(s)])
