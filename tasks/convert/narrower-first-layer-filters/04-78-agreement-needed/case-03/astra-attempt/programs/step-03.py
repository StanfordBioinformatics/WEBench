# WHY: Compute analytic spectral metrics and filter quadratic forms, not network activations.
import numpy as np
from scipy.optimize import nnls
z = np.load("/work/source_weights.npz")
w = z["conv1_w"]
Q = np.array([[1,1,1],[1,-1,0],[1,1,-2]],float)
Q /= np.linalg.norm(Q,axis=1,keepdims=True)
v = np.einsum("kc,ocuv->okuv",Q,w).reshape(32,3,15)
pos = np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
sel = np.flatnonzero(np.abs(pos[:,1])<=1)
dy = pos[:,None,0]-pos[None,:,0]
dx = pos[:,None,1]-pos[None,:,1]
N = 512
f = 2*np.pi*np.fft.fftfreq(N)
rr = f[:,None]**2+f[None,:]**2
def cov(alpha,blur):
    s = (rr+(2*np.pi/128)**2)**(-alpha/2)*np.exp(-blur**2*rr)
    c = np.fft.ifft2(s).real
    c /= c[0,0]
    return c[dy%N,dx%N], c
d = np.sum(z["conv2_w"]**2,axis=(0,2,3))
print("Metric comparisons: alpha, blur, C(1), C(2), optimal equalization L/C scales, CV")
for alpha in [1.8,2.0,2.2,2.4,2.6,2.8]:
    for blur in [0.0,0.35,0.6]:
        cl,cp = cov(alpha,blur)
        cc,_ = cov(alpha+0.4,blur)
        eL=np.einsum("oi,ij,oj->o",v[:,0],cl,v[:,0])
        eC=np.einsum("oki,ij,okj->o",v[:,1:],cc,v[:,1:])
        a=np.stack([eL,eC],axis=1)
        scales,_=nnls(a/d[:,None],np.ones(32))
        ratio=(a@scales)/d
        cv=np.std(ratio)/np.mean(ratio)
        print(alpha,blur, np.round([cp[0,1],cp[0,2]],3),
              np.round(scales,3),round(cv,3))
cl,cp=cov(2.2,0.35)
cc,_=cov(2.6,0.35)
C=np.stack([2.8*cl,0.1*cc,0.1*cc])
T=np.stack([np.linalg.solve(c[np.ix_(sel,sel)],c[sel]) for c in C])
vp=np.einsum("oki,kji->okj",v,T)
Es=np.einsum("oki,kij,okj->o",v,C,v)
Ep=np.einsum("oki,kij,okj->o",vp,C[:,sel][:,:,sel],vp)
print("\nNominal metric: filter, squared norm, retained fraction, variance-preserving gain")
for o in range(32):
    print(o,*np.round([Es[o],Ep[o]/Es[o],np.sqrt(Es[o]/Ep[o])],4))
print("Left-outer-pixel projection coefficients (luminance):")
print(np.round(T[0,:,0].reshape(3,3),4))
print("middle-row left-outer:",np.round(T[0,:,5].reshape(3,3),4))
