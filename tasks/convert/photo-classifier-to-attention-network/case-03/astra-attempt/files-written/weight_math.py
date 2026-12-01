
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, gammaln
from scipy.optimize import brentq

def relu_mean(m,s):
    z=m/s
    return s*np.exp(-z*z/2)/np.sqrt(2*np.pi)+m*ndtr(z)

def infer_scale(m,target,shift=0.,scale=1.):
    target=max(float(target),max(float(m),0.)+.001)
    return brentq(lambda s: relu_mean(m+shift*s,scale*s)-target,1e-9,100.)

def spectral_kernel(w,N,stride=1,pad=None,dilation=1,border=False):
    co,ci,kh,kw=w.shape
    if pad is None: pad=(dilation*(kh-1)//2,dilation*(kw-1)//2)
    ph,pw=pad
    t=np.zeros((co,ci,N,N))
    No=(N+2*ph-dilation*(kh-1)-1)//stride+1
    for y in range(kh):
        fy=np.mean((np.arange(No)*stride-ph+y*dilation>=0)&
                   (np.arange(No)*stride-ph+y*dilation<N)) if border else 1.
        for x in range(kw):
            fx=np.mean((np.arange(No)*stride-pw+x*dilation>=0)&
                       (np.arange(No)*stride-pw+x*dilation<N)) if border else 1.
            t[:,:,(dilation*y-ph)%N,(dilation*x-pw)%N]+=w[:,:,y,x]*np.sqrt(fy*fx)
    return np.fft.fft2(t).conj().transpose(2,3,0,1)

def conv_cov(C,w,stride=1,pad=None,dilation=1,border=False):
    N=C.shape[-1]
    H=spectral_kernel(w,N,stride,pad,dilation,border)
    S=np.fft.fft2(C).transpose(2,3,0,1)
    T=(H@S)@H.swapaxes(-1,-2).conj()
    if stride>1:
        n=N//stride
        T=T.reshape(stride,n,stride,n,w.shape[0],w.shape[0]).sum((0,2))/stride**2
    return np.fft.ifft2(T.transpose(2,3,0,1)).real

def std0(C):
    return np.sqrt(np.maximum(np.diag(C[:,:,0,0]),1e-14))

def rescale_cov(C,s):
    q=s/std0(C)
    return C*q[:,None,None,None]*q[None,:,None,None]

def relu_cov(C,m,terms=20):
    s=std0(C); z=m/s
    rho=np.clip(C/s[:,None,None,None]/s[None,:,None,None],-1,1)
    phi=np.exp(-z*z/2)/np.sqrt(2*np.pi)
    first=s*ndtr(z)
    out=rho*first[:,None,None,None]*first[None,:,None,None]
    power=rho.copy()
    for n in range(2,terms+1):
        power*=rho
        a=s*phi*eval_hermitenorm(n-2,-z)*np.exp(-.5*gammaln(n+1))
        out+=power*a[:,None,None,None]*a[None,:,None,None]
    mean=relu_mean(m,s)
    var=(s*s+m*m)*ndtr(z)+m*s*phi-mean*mean
    for j in range(len(s)): out[j,j,0,0]=max(var[j],0.)
    return out,mean,ndtr(z)

def full_conv4(w):
    t=np.zeros((96,96,3,3))
    for g in range(4):
        t[g*24:(g+1)*24,g*24:(g+1)*24]=w[g*24:(g+1)*24]
    return t
