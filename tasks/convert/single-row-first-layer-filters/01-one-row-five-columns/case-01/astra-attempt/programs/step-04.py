# WHY: Fit a low-dimensional kernel-space metric using only source-weight norm equalization.
import numpy as np
from scipy.optimize import least_squares

d=np.load("/work/source_weights.npz")
w=d["conv1_w"]
Q=np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
Q/=np.linalg.norm(Q,axis=1,keepdims=True)
wf=np.einsum("ac,ocuv->oauv",Q,w).reshape(32,3,15)
coords=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
delta=coords[:,None,:]-coords[None,:,:]
N=128
f=2*np.pi*np.fft.fftfreq(N)
lap=4*np.sin(f[:,None]/2)**2+4*np.sin(f[None,:]/2)**2
base=lap+(2*np.pi/64)**2

def metric(p):
    alpha=p[0]
    ce=np.array([1.,np.exp(p[1]),np.exp(p[2])])
    ce*=3/ce.sum()
    cov=np.fft.ifft2(base**(-alpha)).real
    cov/=cov[0,0]
    C=cov[delta[:,:,0]%N,delta[:,:,1]%N]
    return C,ce,cov[0,1]

def energies(p):
    C,ce,_=metric(p)
    return np.einsum("oai,ij,oaj,a->o",wf,C,wf,ce)

def res(p):
    z=.5*np.log(energies(p))
    return z-z.mean()

p0=np.array([1.6,np.log(.24/2.7),np.log(.06/2.7)])
fit=least_squares(res,p0,bounds=([.8,np.log(.005),np.log(.001)],
                               [2.2,np.log(.3),np.log(.15)]))
C,ce,rho=metric(fit.x)
print("metric parameters: spatial exponent, chromatic/luminance ratios",fit.x[0],np.exp(fit.x[1:]))
print("colour eigenvalues",ce,"adjacent spatial metric",rho)
print("source norms",np.round(np.sqrt(energies(fit.x)),4))
print("log norm spread",np.std(res(fit.x)))
# Assess parameter stability by omitting one filter at a time.
params=[]
for k in range(32):
    mask=np.arange(32)!=k
    def rleave(p):
        z=.5*np.log(energies(p)[mask])
        return z-z.mean()
    ff=least_squares(rleave,fit.x,bounds=([.8,np.log(.005),np.log(.001)],
                                       [2.2,np.log(.3),np.log(.15)]))
    params.append(ff.x)
params=np.array(params)
print("leave-one-filter-out exponent range",params[:,0].min(),params[:,0].max())
print("leave-one-filter-out colour ratio ranges",
      np.exp(params[:,1:]).min(axis=0),np.exp(params[:,1:]).max(axis=0))
np.savez("/work/kernel_metric.npz",C=C,ce=ce,Q=Q,coords=coords,parameters=fit.x)
