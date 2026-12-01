# WHY: Construct spatial covariance metrics from stated natural-image spectral priors and compare weight-only kernel reductions.
import numpy as np
D=np.load("/work/source_weights.npz")
w=D["conv1_w"]
Q=np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
Q/=np.linalg.norm(Q,axis=1)[:,None]
wc=np.einsum("ac,ocij->oaij",Q,w).reshape(32,3,15)
xy=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
keep=np.where(np.abs(xy[:,1])<=1)[0]
N=512
fy=np.fft.fftfreq(N)*2*np.pi
Y,X=np.meshgrid(fy,fy,indexing="ij")
r2=X*X+Y*Y
def cov(alpha,blur,k0=2*np.pi/64):
    psd=(r2+k0*k0)**(-alpha/2)*np.exp(-blur**2*r2)
    ac=np.fft.ifft2(psd).real
    C=ac[(xy[:,None,0]-xy[None,:,0])%N,
         (xy[:,None,1]-xy[None,:,1])%N]
    return C/C[0,0]
def projection(C,dc=True):
    A=C[np.ix_(keep,keep)]
    B=C[np.ix_(keep,np.arange(15))]
    T=np.linalg.solve(A,B)
    if dc:
        u=np.linalg.solve(A,np.ones(9))
        T+=u[:,None]*(1-T.sum(axis=0))[None,:]/u.sum()
    return T
Tfold=np.zeros((9,15))
Tlinear=np.zeros((9,15))
for p,(y,x) in enumerate(xy):
    if abs(x)<=1:
        j=np.where((xy[keep]==[y,x]).all(axis=1))[0][0]
        Tfold[j,p]=Tlinear[j,p]=1
    else:
        j=np.where((xy[keep]==[y,np.sign(x)]).all(axis=1))[0][0]
        j0=np.where((xy[keep]==[y,0]).all(axis=1))[0][0]
        Tfold[j,p]=1
        Tlinear[j,p]=2
        Tlinear[j0,p]=-1
print("Prior: alpha, blur, covariance lags (1,0),(2,0), relative projection error, fold error, linear error")
prior_list=[(2,0),(2,.35),(2,.5),(2,.65),(2.5,.35),(3,0),(3,.4)]
amp=np.array([1,.08,.025])
def loss(T,C):
    R=np.zeros((15,15))
    R[keep,:]=T
    R-=np.eye(15)
    er=np.einsum("oai,ij,oaj,a->",wc,R.T@C@R,wc,amp)
    den=np.einsum("oai,ij,oaj,a->",wc,C,wc,amp)
    return er/den
for alpha,blur in prior_list:
    C=cov(alpha,blur)
    T=projection(C)
    print(alpha,blur,np.round(C[7,[8,9]],4),
          np.round([loss(A,C) for A in [T,Tfold,Tlinear]],4))
    print("  weights for extrapolating left middle pixel:\n",np.round(T[:,5].reshape(3,3),3))
    v=np.einsum("oai,ij,oaj,a->o",wc,C,wc,amp)
    wp=wc@T.T
    vp=np.einsum("oai,ij,oaj,a->o",wp,C[np.ix_(keep,keep)],wp,amp)
    print("  per-filter retained prior-energy:",np.round(vp/v,3))
print("RGB/DC-preserving nearest-column-fold candidate saved as a baseline.")
base=w[:,:,:,1:4].copy()
base[:,:,:,0]+=w[:,:,:,0]
base[:,:,:,2]+=w[:,:,:,4]
np.savez("/work/fold.npz",conv1_w=base,conv1_b=D["conv1_b"])
np.savez("/work/prior_setup.npz",xy=xy,keep=keep,Q=Q,Tfold=Tfold,Tlinear=Tlinear)
