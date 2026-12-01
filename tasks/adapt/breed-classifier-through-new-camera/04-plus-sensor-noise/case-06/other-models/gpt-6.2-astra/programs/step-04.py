# WHY: Use a family of natural-image frequency metrics and the folded-BN unit-norm clue to estimate colour/spatial scales from weights alone.
# This only evaluates quadratic norms of weight tensors.
import numpy as np
from scipy.optimize import least_squares
w=W['conv1_w']
b=W['conv1_b']
m=np.linalg.lstsq(np.c_[w.sum(axis=(2,3)),np.ones(32)],-b,rcond=None)[0]
print('implied RGB for common offset',m[:3]*.25+.5,'offset',-m[-1])
N=64; f=np.fft.fftfreq(N)
F=np.sqrt(f[:,None]**2+f**2)
wf=np.fft.fft2(w,s=(N,N),axes=(-2,-1))
U=np.array([[.299,.587,.114],[1.,-1,0],[0.,-1,1.]])
T=np.linalg.inv(U)
wu=np.einsum('ocij,cd->odij',wf,T)
# metric model: power-law with low-frequency knee, sharpening/attenuation at highest frequencies; different luma/chroma slopes and scales.
def parts(x):
    alpha=np.array([x[0],x[1],x[1]])
    P=(F**2+np.exp(x[2:5,None,None])**2)**(-alpha[:,None,None]/2)
    P*=np.exp(-x[5:8,None,None]*F**2)
    P/=P.mean(axis=(1,2))[:,None,None]
    sig=np.exp(x[8:11])
    S=np.array([[1,x[11],x[12]],[x[11],1,x[13]],[x[12],x[13],1]])*sig[:,None]*sig[None,:]
    return np.sqrt(P),S
def norms(x):
    P,S=parts(x)
    WP=wu*P
    return np.sqrt(np.maximum(np.einsum('ocxy,cj,ojxy->o',WP.conj(),S,WP).real/N**2,1e-6))
x0=np.array([2,2.5,*np.log([.018,.018,.018]),1,1,1,*np.log([1,.32,.36]),0,0,0])
def res(x):
    # weak regularization on otherwise underdetermined quantities (dimensionless norm residuals)
    prior=(x-x0)*[.07,.065,.03,.03,.03,.008,.008,.008,.02,.02,.02,.08,.08,.08]
    return np.r_[np.log(norms(x)),prior]
r=least_squares(res,x0,bounds=([1,1,*np.log([.003]*3),-3,-3,-3,-1,-3,-3,-.7,-.7,-.7],[4,4.5,*np.log([.08]*3),10,30,30,1,1,1,.7,.7,.7]))
x=r.x
print('slopes, knees, quadratic decay, stds, correlations',x[:2],np.exp(x[2:5]),x[5:8],np.exp(x[8:11]),x[11:])
print('norms with initial metric',norms(x0).round(2))
print('norms with inferred metric',norms(x).round(2))
print('metric total normalized covariance',np.round(T@parts(x)[1]@T.T,3))
