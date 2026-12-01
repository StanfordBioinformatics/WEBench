# WHY: Compute weight-derived covariance/scale proxies and generic Gaussian order-statistic integrals.
# No image is supplied to a network, and no per-input output or hidden activation is computed.
import numpy as np
from scipy.optimize import lsq_linear
from scipy.special import ndtr
from numpy.polynomial.hermite import hermgauss
from numpy.polynomial.legendre import leggauss
z=np.load('/work/weights.npz')
def coeffmat(w,ni,no,stride,pad,dilation=1):
    kh,kw=w.shape[2:]; py,px=pad
    fy=np.array([np.mean((np.arange(no)*stride+k*dilation-py>=0)&
                        (np.arange(no)*stride+k*dilation-py<ni)) for k in range(kh)])
    fx=np.array([np.mean((np.arange(no)*stride+k*dilation-px>=0)&
                        (np.arange(no)*stride+k*dilation-px<ni)) for k in range(kw)])
    return np.einsum('oiyx,y,x->oi',w,fy,fx)
def affine_coeff(K,b,ridge):
    s=K.sum(1); mu=-s@b/(s@s)
    v=lsq_linear(np.vstack([K,np.sqrt(ridge)*np.eye(K.shape[1])]),
                 np.r_[-b,np.sqrt(ridge)*np.full(K.shape[1],mu)],
                 bounds=(.03,1.2)).x
    return mu,v
K2=coeffmat(z['conv2_w'],32,16,2,(2,1))
K3=coeffmat(z['conv3_w'],16,16,1,(2,2),2)
mu1,v1=affine_coeff(K2,z['conv2_b'],.2)
mu2,v2=affine_coeff(K3,z['conv3_b'],.2)
print('Affine coefficients:',mu1,mu2)
print('Coefficient vector ranges:',[v1.min(),v1.max()],[v2.min(),v2.max()])
# Cross-spectral Gram of conv2 filters, with diagonal channel weights derived from v1.
N=32
F=np.fft.fft2(z['conv2_w'],s=(N,N),axes=(-2,-1))
F=F*np.sqrt((np.pi-1)*v1*v1)[None,:,None,None]
Ft=F.transpose(2,3,0,1)
spectral_gram=Ft@Ft.conj().swapaxes(-1,-2)
freq=2*np.pi*np.fft.fftfreq(N)
rr=freq[:,None]**2+freq[None,:]**2
w3=z['conv3_w']; offsets=[(2*y-2,2*x-2) for y in range(3) for x in range(3)]
filters=[w3[:,:,y,x] for y in range(3) for x in range(3)]
beta_proxy=z['conv3_b']+K3@v2
gh,gw=hermgauss(40); gh*=np.sqrt(2); gw/=np.sqrt(np.pi)
lt,lw=leggauss(80); ts=(lt+1)*4; tw=lw*4
saved={}
for smoothing in [0.,.5,1.,1.5]:
    spec=spectral_gram*np.exp(-smoothing*smoothing*rr)[:,:,None,None]
    corr=np.fft.ifft2(spec.transpose(2,3,0,1),axes=(-2,-1)).real
    norms=np.sqrt(np.maximum(np.diag(corr[:,:,0,0]),1e-12))
    denom=np.outer(norms,norms)
    covariance={}
    amplitude=np.outer(v2,v2)
    for dy in range(-5,6):
        for dx in range(-5,6):
            r=np.clip(corr[:,:,(2*dy)%N,(2*dx)%N]/denom,-1,1)
            covariance[dy,dx]=amplitude*(np.sqrt(np.maximum(0,1-r*r))+(np.pi-np.arccos(r))*r-1)
    qs=[]
    for sy,sx in [(0,0),(1,0),(0,1),(1,1),(1,-1)]:
        q=np.zeros(96)
        for (ay,ax),fa in zip(offsets,filters):
            for (by,bx),fb in zip(offsets,filters):
                q+=np.einsum('oi,ij,oj->o',fa,covariance[sy+by-ay,sx+bx-ax],fb,optimize=True)
        qs.append(q)
    sd=np.sqrt(np.maximum(qs[0],1e-12))
    rho=np.clip(np.mean(qs[1:],axis=0)/np.maximum(qs[0],1e-12),0,.98)
    # Generic expectation of max(0,Z1,Z2,Z3,Z4), using an equicorrelation approximation.
    scale=[]
    for sig,r,be in zip(sd,rho,beta_proxy):
        arg=(ts[:,None]-be/sig-np.sqrt(r)*gh[None,:])/np.sqrt(1-r)
        cdf=(ndtr(arg)**4)@gw
        scale.append(sig*np.dot(tw,1-cdf))
    scale=np.array(scale)
    saved[str(smoothing)]=scale
    print('spatial covariance parameter',smoothing,
          'quadratic-norm mean',round(sd.mean(),3),'mean adjacent correlation',round(rho.mean(),3),
          'order-statistic scale mean/median',np.round([scale.mean(),np.median(scale)],3),
          'range',np.round([scale.min(),scale.max()],3))
np.savez('/work/scale_proxies.npz',**saved)
