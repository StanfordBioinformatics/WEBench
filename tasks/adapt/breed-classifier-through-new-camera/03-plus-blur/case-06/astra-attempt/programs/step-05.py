# WHY: Compose blur, padding, and spatial covariance matrices, then project kernels in weight space; no network is evaluated.
import numpy as np
from scipy.special import ive
z=np.load("/work/source_weights.npz")
N=64; centers=np.arange(0,N,2); blur=z["cam_blur"]
B=np.zeros((N,N))
for i in range(N):
    for j,k in enumerate(blur):
        r=i+j-5
        if r<0: r=-r
        if r>=N: r=2*(N-1)-r
        B[i,r]+=k
d=np.abs(np.arange(N)[:,None]-np.arange(N)[None,:])
ts=np.exp(np.linspace(-11,np.log(15000),120))
alpha=1.80223769; cut=.1
qw=np.exp(alpha*np.log(ts)-cut**2*ts)*ive(0,2*ts)**2
qw/=qw.sum()
def tap_gram(C, offsets1, offsets2):
    a=centers[:,None]+np.array(offsets1)[None,:]
    b=centers[:,None]+np.array(offsets2)[None,:]
    valid=(a>=0)&(a<N); valid2=(b>=0)&(b<N)
    ca=np.clip(a,0,N-1); cb=np.clip(b,0,N-1)
    return np.mean(C[ca[:,:,None],cb[:,None,:]]*valid[:,:,None]*valid2[:,None,:],axis=0)
oh=np.arange(-1,2); ow=np.arange(-2,3)
H=np.zeros((15,15)); K=H.copy(); G=H.copy()
for t,q in zip(ts,qw):
    if q<1e-14: continue
    R=ive(d,2*t)/ive(0,2*t)
    BB=B@R@B.T; BP=B@R
    H+=q*np.kron(tap_gram(BB,oh,oh),tap_gram(BB,ow,ow))
    K+=q*np.kron(tap_gram(BP,oh,oh),tap_gram(BP,ow,ow))
    G+=q*np.kron(tap_gram(R,oh,oh),tap_gram(R,ow,ow))
w=z["conv1_w"].reshape(96,15).T
T=np.linalg.solve(H,K)
# Compare unconstrained projection and a DC-preserving projection, using coefficient-space diagnostics.
one=np.ones(15); v=np.linalg.solve(H,one); v/=one@v
Tc=T+v[:,None]*(one-one@T)[None,:]
for name,tt in [("border-aware",T),("border-aware-DC",Tc)]:
    a=tt@w
    E=np.sum(w*(G@w)); Ea=np.sum(a*(H@a))
    err=E-2*np.sum(a*(K@w))+Ea
    print(name,"coefficient norm ratio",np.linalg.norm(a)/np.linalg.norm(w),
          "relative weighted operator error",err/E,"energy ratio",Ea/E,
          "max kernel coefficient",abs(a).max(),
          "DC relative error",np.linalg.norm(one@a-one@w)/np.linalg.norm(one@w))
print("H condition",np.linalg.cond(H))
np.savez("/work/spatial_operators.npz",H=H,K=K,G=G,T=T,Tdc=Tc,B=B,ts=ts)
