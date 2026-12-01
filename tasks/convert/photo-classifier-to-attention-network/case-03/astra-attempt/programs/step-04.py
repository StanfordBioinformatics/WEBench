# WHY: Build weight-only covariance algebra and infer an input covariance from
# folded-normalization scale equations. No network is evaluated on any input.
import numpy as np
from scipy.optimize import nnls
from pathlib import Path

code = r'''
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
'''
Path('/work/weight_math.py').write_text(code)
import sys
sys.path.insert(0,'/work')
from weight_math import spectral_kernel

w=np.load('/work/source_weights.npz')
n=np.load('/work/normalization.npz')
N=64
f=np.fft.fftfreq(N)
heat=2*(np.sin(np.pi*f)[:,None]**2+np.sin(np.pi*f)[None,:]**2)
lengths=np.array([0.,.5,1.,2.,4.,8.,16.,32.])
dirs=np.array([[1,1,1],[1,0,0],[0,1,0],[0,0,1],[1,-1,0],[1,1,-2]],float)
dirs/=np.linalg.norm(dirs,axis=1,keepdims=True)
H=spectral_kernel(w['conv1_w'],N,stride=2,pad=(1,2),border=True)
basis=[]; cols=[]; desc=[]
for j,d in enumerate(dirs):
    hd=H@d
    power=(hd.real**2+hd.imag**2)
    for L in lengths:
        spec=np.exp(-L*L*heat)
        spec/=spec.mean()
        cols.append(np.mean(power*spec[:,:,None],axis=(0,1)))
        basis.append(np.outer(d,d)[:,:,None,None]*spec)
        desc.append((j,L))
M=np.array(cols).T
target=n['sig1']**2
# A fixed small Tikhonov penalty picks a stable nonnegative PSD covariance.
coef=nnls(np.vstack([M,.025*np.eye(M.shape[1])]),
          np.r_[target,np.zeros(M.shape[1])],maxiter=10000)[0]
S=sum(c*b for c,b in zip(coef,basis))
C=np.fft.ifft2(S).real
print('scale-equation relative residual:',np.linalg.norm(M@coef-target)/np.linalg.norm(target))
print('inferred pixel covariance:\n',np.round(C[:,:,0,0],4))
print('nonzero spectral coefficients:',[(desc[i],round(float(c),4)) for i,c in enumerate(coef) if c>.01])
np.savez('/work/input_covariance.npz',C=C,coef=coef,lengths=lengths,dirs=dirs)
