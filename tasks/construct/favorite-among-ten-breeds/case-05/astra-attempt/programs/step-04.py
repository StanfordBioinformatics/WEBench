# WHY: Analyze normalization directions and construct reusable weight-algebra utilities, without network evaluation.
import numpy as np
from scipy.optimize import lsq_linear
D=np.load('/work/source_weights.npz')
C=np.load('/work/centering.npz')
w=D['conv1_w']; b=D['conv1_b']
A=w.sum((2,3))
m0=np.linalg.lstsq(A,-b,rcond=None)[0]
beta1=b+A@m0
print("Input centering direction from conv1 weights/bias:",np.round(m0,4))
print("conv1 residual biases:",np.round(beta1,3))
out={'m0':m0,'beta1':beta1}
for n,prior in [(2,.30),(3,.28),(4,.65),(5,.78),(6,.34)]:
    A=C[f'A{n}']; b=D[f'conv{n}_b']
    U,s,Vt=np.linalg.svd(A,full_matrices=False)
    # Generalized cross-validation is applied to a weight/bias linear system, not examples.
    base=np.full(A.shape[1],prior)
    r=-b-A@base
    ur=U.T@r
    grid=np.geomspace(1e-4,2,81)*np.median(s)**2
    score=[]
    for lam in grid:
        fit=U@((s*s/(s*s+lam))*ur)
        df=np.sum(s*s/(s*s+lam))
        score.append(np.sum((r-fit)**2)/(len(b)-df)**2)
    lam=grid[np.argmin(score)]
    # Keep a mild regularization floor for square, nearly singular weight systems.
    lam=max(lam,.08*np.median(s)**2)
    mu=lsq_linear(np.vstack([A,np.sqrt(lam)*np.eye(A.shape[1])]),
                  np.r_[-b,np.sqrt(lam)*base],bounds=(.04,2.5),tol=1e-11).x
    beta=b+A@mu
    out[f'm{n-1}']=mu
    out[f'beta{n}']=beta
    out[f'A{n}']=A
    print("layer",n,"ridge",round(lam,5),"center stats",np.round(np.quantile(mu,[0,.25,.5,.75,1]),3),
          "residual rms",round(np.sqrt(np.mean(beta**2)),4))
np.savez('/work/normalization_directions.npz',**out)

code=r'''
import numpy as np
from scipy.optimize import nnls
from scipy.special import ndtr
from scipy.optimize import brentq

def average_sum(w, size, stride=1, dilation=1, groups=1):
    out,inc,kh,kw=w.shape
    oh=(size+2*(dilation*(kh-1)//2)-dilation*(kh-1)-1)//stride+1
    ow=(size+2*(dilation*(kw-1)//2)-dilation*(kw-1)-1)//stride+1
    fh=np.array([np.mean((np.arange(oh)*stride+dilation*(r-kh//2)>=0)&
                        (np.arange(oh)*stride+dilation*(r-kh//2)<size)) for r in range(kh)])
    fw=np.array([np.mean((np.arange(ow)*stride+dilation*(r-kw//2)>=0)&
                        (np.arange(ow)*stride+dilation*(r-kw//2)<size)) for r in range(kw)])
    small=np.einsum('oihw,h,w->oi',w,fh,fw)
    full=np.zeros((out,inc*groups))
    for g in range(groups):
        full[g*(out//groups):(g+1)*(out//groups),g*inc:(g+1)*inc]=small[g*(out//groups):(g+1)*(out//groups)]
    return full

def expand_group(w,groups=4):
    o,i,h,k=w.shape
    r=np.zeros((o,i*groups,h,k))
    for g in range(groups):
        r[g*(o//groups):(g+1)*(o//groups),g*i:(g+1)*i]=w[g*(o//groups):(g+1)*(o//groups)]
    return r

def adjoint_weights(a,w,dilation=1):
    # a is a bank of readout weight tensors, not an activation.
    # Compose these readouts with a stride-one, zero-padded convolution.
    n,o,h,ww=a.shape
    out=np.zeros((n,w.shape[1],h,ww))
    kh,kw=w.shape[2:]
    for iy in range(kh):
        dy=dilation*(iy-kh//2)
        py=slice(max(0,-dy),min(h,h-dy))
        iy2=slice(max(0,dy),min(h,h+dy))
        for ix in range(kw):
            dx=dilation*(ix-kw//2)
            px=slice(max(0,-dx),min(ww,ww-dx))
            ix2=slice(max(0,dx),min(ww,ww+dx))
            out[:,:,iy2,ix2]+=np.einsum('nohw,oi->nihw',a[:,:,py,px],w[:,:,iy,ix],optimize=True)
    return out

def relu_gaussian_mean(mean,sd):
    sd=np.maximum(sd,1e-12)
    t=mean/sd
    return sd*np.exp(-.5*t*t)/np.sqrt(2*np.pi)+mean*ndtr(t)

def scale_from_direction(mu,beta):
    # Scalar normalization identity; no network is evaluated.
    result=[]
    for m,b in zip(mu,beta):
        if m<=max(b,0)+1e-6:
            result.append(max(.08,2.5*m))
        else:
            result.append(brentq(lambda s: relu_gaussian_mean(b,s)-m,1e-5,max(10.,10*m+10*abs(b))))
    return np.asarray(result)

def mean_parameter(mu,sd):
    # Invert the same scalar analytic normalization identity.
    return np.array([brentq(lambda b: relu_gaussian_mean(b,s)-m,-20*s-10,20*s+10)
                     for m,s in zip(mu,sd)])
'''
open('/work/weight_utils.py','w').write(code)
print("Saved weight-only utilities.")
