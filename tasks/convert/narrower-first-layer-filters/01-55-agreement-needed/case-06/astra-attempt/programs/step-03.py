# WHY: Analyze kernel spectra and analytic support-reduction projections, using weights and geometry only.
import numpy as np
from scipy.linalg import null_space
S=np.load("/work/source_weights.npz")
w=S["conv1_w"]
np.set_printoptions(precision=4,suppress=True,linewidth=150)
Q=np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
Q/=np.linalg.norm(Q,axis=1)[:,None]
v=np.einsum("ac,ocuv->oauv",Q,w)
print("Energy in luminance and two colour-opponent axes:",np.sum(v*v,axis=(0,2,3)))
print("Per-filter luminance energy fraction:",np.sum(v[:,0]**2,axis=(1,2))/np.sum(w*w,axis=(1,2,3)))
print("First-layer spatial moments, summed over RGB: [DC, x, y]")
y,x=np.meshgrid(np.arange(-1,2),np.arange(-2,3),indexing="ij")
print(np.stack([w.sum((1,2,3)),(w*x).sum((1,2,3)),(w*y).sum((1,2,3))],axis=1))
print("conv2 per-input-channel energy:",np.sum(S["conv2_w"]**2,axis=(0,2,3)))
c2=S["conv2_w"]
for fy,fx in [(0,0),(0,.125),(.125,0),(.125,.125),(0,.25),(.25,0),(.25,.25),(0,.5),(.5,0),(.5,.5)]:
    yy,xx=np.meshgrid(np.arange(5)-2,np.arange(3)-1,indexing="ij")
    z=np.einsum("oiuv,uv->oi",c2,np.exp(-2j*np.pi*(fy*yy+fx*xx)))
    print("conv2 kernel spectral energy",fy,fx,np.sum(abs(z)**2))

# A fixed family of frequency-weighted kernel metrics; these are not images.
N=256
f=np.fft.fftfreq(N)
fy,fx=np.meshgrid(f,f,indexing="ij")
r2=fx*fx+fy*fy+(1/64)**2
coords=np.stack([y.ravel(),x.ravel()],axis=1)
inner=np.flatnonzero(abs(coords[:,1])<=1)
d=coords[:,None,:]-coords[None,:,:]
one=np.ones(len(inner))
for alpha in [2.,2.4,2.8,3.2]:
    spec=r2**(-alpha/2)
    cov=np.fft.ifft2(spec).real
    cov/=cov[0,0]
    C=cov[d[:,:,0]%N,d[:,:,1]%N]
    A=C[np.ix_(inner,inner)]
    B=C[inner]
    P=np.linalg.solve(A,B)
    # Exact DC preservation in the metric-minimizing support projection.
    u=np.linalg.solve(A,one)
    P+=u[:,None]*(1-P.sum(axis=0))[None,:]/u.sum()
    ww=w.reshape(32,3,15)
    t=np.einsum("kj,ocj->ock",P,ww)
    emb=np.zeros_like(ww);emb[:,:,inner]=t
    e=emb-ww
    Ccolor=.9*np.ones((3,3))+.1*np.eye(3)
    srcvar=np.einsum("ocj,cd,jk,odk->o",ww,Ccolor,C,ww)
    dstvar=np.einsum("ocj,cd,jk,odk->o",emb,Ccolor,C,emb)
    err=np.einsum("ocj,cd,jk,odk->o",e,Ccolor,C,e)
    print("\nSpectral exponent",alpha,"cov nearest",C[7,8])
    print("Projection of left outer middle coefficient:\n",P[:,5].reshape(3,3))
    print("Relative metric error:",np.sqrt(err/srcvar))
    print("Variance-restoring gains:",np.sqrt(srcvar/dstvar))
