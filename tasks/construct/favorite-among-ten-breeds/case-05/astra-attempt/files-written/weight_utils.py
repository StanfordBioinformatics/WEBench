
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

def psqrt(a,inverse=False):
    d,u=np.linalg.eigh((a+a.T)*.5)
    d=np.maximum(d,max(float(d.max())*1e-8,1e-10))
    return (u*(d**(-.5 if inverse else .5)))@u.T

def spatial_metric(h,w,rho=.65,dilation=1):
    y,x=np.meshgrid(np.arange(h)*dilation,np.arange(w)*dilation,indexing='ij')
    pos=np.c_[y.ravel(),x.ravel()]
    return rho**np.sum(abs(pos[:,None]-pos[None,:]),axis=2)

def embed_weights(w,channel_metric,spatial):
    w=w.reshape(w.shape[0],w.shape[1],-1)
    return np.einsum('oit,ij,ts->ojs',w,psqrt(channel_metric),psqrt(spatial),optimize=True).reshape(w.shape[0],-1)

def angular_metric(embedding,scales,diagonal=.5):
    n=np.maximum(np.linalg.norm(embedding,axis=1),1e-10)
    c=(embedding/n[:,None])@(embedding/n[:,None]).T
    c=(1-diagonal)*c+diagonal*np.eye(len(c))
    return scales[:,None]*c*scales[None,:]

def scalar_relu_sd(beta,sigma):
    t=beta/np.maximum(sigma,1e-10)
    phi=np.exp(-.5*t*t)/np.sqrt(2*np.pi)
    m=sigma*phi+beta*ndtr(t)
    second=(sigma*sigma+beta*beta)*ndtr(t)+beta*sigma*phi
    return np.sqrt(np.maximum(second-m*m,1e-12))

def axis_projection(old,new,rho=.75,moment=0.):
    old=np.asarray(old,dtype=float); new=np.asarray(new,dtype=float)
    C=rho**abs(new[:,None]-new[None,:])
    cross=rho**abs(old[:,None]-new[None,:])
    P=np.linalg.solve(C,cross.T).T
    one=np.ones(len(new))
    v=np.linalg.solve(C,one); v/=one@v
    P+=(1-P@one)[:,None]*v
    if moment:
        # Preserve a stated fraction of the first spatial moment, while preserving DC.
        d=new-np.mean(new)
        u=np.linalg.solve(C,d)
        u-=v*(one@u)
        u/=new@u
        P+=moment*(old-P@new)[:,None]*u
    return P

def project_kernel(w,oldy,oldx,newy=(-1,0,1),newx=(-1,0,1),rho=.7,moment=0.):
    Py=axis_projection(oldy,newy,rho,moment)
    Px=axis_projection(oldx,newx,rho,moment)
    return np.einsum('oihw,ha,wb->oiab',w,Py,Px,optimize=True)

def normalized_rows(e,scale,beta=None):
    z=e*(scale/np.maximum(np.linalg.norm(e,axis=1),1e-10))[:,None]
    if beta is not None:
        z=np.c_[z,beta]
    return z

def quadratic_metric(E,beta,sigma):
    U=E/np.maximum(np.linalg.norm(E,axis=1,keepdims=True),1e-12)
    rho=np.clip(U@U.T,-1,1)
    t=beta/np.maximum(sigma,1e-12)
    a=sigma*ndtr(t)
    b=sigma*np.exp(-.5*t*t)/np.sqrt(4*np.pi)
    sd=scalar_relu_sd(beta,sigma)
    return a[:,None]*rho*a[None,:]+b[:,None]*(rho*rho)*b[None,:]+np.diag(np.maximum(sd*sd-a*a-b*b,1e-10))

def mixed_spatial(h,w,theta,nodes,dilation=1):
    return sum(t*spatial_metric(h,w,float(r),dilation) for t,r in zip(theta,nodes))
