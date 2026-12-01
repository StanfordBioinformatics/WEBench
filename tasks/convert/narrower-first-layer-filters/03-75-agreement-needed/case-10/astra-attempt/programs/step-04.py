# WHY: Evaluate covariance-weighted norms and a DC-preserving energy-restoration formula using weights only; no inputs or activations are computed.
import numpy as np
D=np.load("/work/source_weights.npz")
S=np.load("/work/prior_setup.npz")
w=D["conv1_w"]
Q=S["Q"]; xy=S["xy"]; keep=S["keep"]
wc=np.einsum("ac,ocij->oaij",Q,w).reshape(32,3,15)
N=512
f=np.fft.fftfreq(N)*2*np.pi
Y,X=np.meshgrid(f,f,indexing="ij")
r2=X*X+Y*Y
def cov(alpha,blur):
    ac=np.fft.ifft2((r2+(2*np.pi/64)**2)**(-alpha/2)*np.exp(-blur**2*r2)).real
    C=ac[(xy[:,None,0]-xy[None,:,0])%N,(xy[:,None,1]-xy[None,:,1])%N]
    return C/C[0,0]
def proj(C):
    A=C[np.ix_(keep,keep)]
    u=np.linalg.solve(A,np.ones(9)); u/=u.sum()
    T=np.linalg.solve(A,C[keep,:])
    T+=u[:,None]*(1-T.sum(0))
    return T,u
amp=np.array([3,.15,.04])
for alpha,blur in [(2,.35),(2,.5),(2,.65),(2.5,.35),(2.5,.5),(3,.4)]:
    C=cov(alpha,blur)
    T,u=proj(C)
    A=C[np.ix_(keep,keep)]
    wp=wc@T.T
    wd=wc.sum(-1)[:,:,None]*u
    wa=wp-wd
    vs=np.einsum("oai,ij,oaj,a->o",wc,C,wc,amp)
    vd=np.einsum("oai,ij,oaj,a->o",wd,A,wd,amp)
    va=np.einsum("oai,ij,oaj,a->o",wa,A,wa,amp)
    gain=np.sqrt(np.maximum(vs-vd,0)/va)
    print("\nprior",alpha,blur)
    print("  source squared kernel norms under prior:",np.round(vs,3))
    print("  full DC-preserving energy-correction gains:",np.round(gain,3))
# A weight-to-weight least-squares diagnostic of folded bias versus filter DC.
dc=w.sum((2,3))
fit=np.linalg.lstsq(np.column_stack([np.ones(32),-dc]),D["conv1_b"],rcond=None)[0]
res=D["conv1_b"]-np.column_stack([np.ones(32),-dc])@fit
print("\nBias/DC weight regression: intercept, implied RGB mean:",fit)
print("residual RMS:",np.sqrt(np.mean(res**2)))
