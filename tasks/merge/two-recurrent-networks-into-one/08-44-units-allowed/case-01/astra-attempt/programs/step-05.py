# WHY: Compute analytical input autocovariances and weight-only reduction candidates; generate validation inputs without evaluating networks.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, svd
S=np.load("/work/shared16.npz")
f,g,b,c=[S[k] for k in ["F","G","d","C"]]
lags=48
R=np.zeros((lags,8,8))
controlvar=65/192
noisevar=np.mean(np.arange(16,65)*(np.arange(16,65)+1)/(3*64**2))
pulsevar=np.mean((np.arange(32,65)/64)**2)
for k in range(lags):
    R[k,:3,:3]=np.eye(3)*controlvar*np.mean(np.maximum(np.arange(8,49)-k,0))/28
R[0,3:6,3:6]=np.eye(3)*noisevar
for k in range(3):
    occ=np.mean(np.maximum(np.arange(1,4)-k,0))/25
    R[k,6:8,6:8]=pulsevar*occ*np.array([[1,.25],[.25,.75]])
def covariance(A,B):
    force=B@R[0]@B.T
    Ak=np.eye(A.shape[0])
    for k in range(1,len(R)):
        Ak=Ak@A
        cross=Ak@B@R[k]@B.T
        force+=cross+cross.T
    P=solve_discrete_lyapunov(A,force)
    return (P+P.T)/2
Pcol=covariance(f,g)
m=np.linalg.solve(np.eye(16)-f,b)
print("input variances",np.diag(R[0]))
print("linear stationary mean norm",np.linalg.norm(m),"std norm",np.sqrt(np.trace(Pcol)))
print("linear candidate (not network activation) RMS bounds per source")
D=np.load("/work/linear_parts.npz"); D0=np.load("/work/sources.npz")
for p,off in [("A",0),("B",48)]:
    U=S["U"][off:off+48]
    z=D[p+"_z"]
    N=(f-np.eye(16)*0) # dimensions only; candidate map uses actual source constant gates
    L=D[p+"_L"]
    nn=D0[p+"_W_hh"].reshape(3,64,64)[2][np.ix_(L,L)]*D[p+"_r"][:,None]
    nn=nn@U
    print(p,"linear-state RMS range",np.sqrt(np.diag(U@(Pcol+np.outer(m,m))@U.T)).min(),
          np.sqrt(np.diag(U@(Pcol+np.outer(m,m))@U.T)).max())
    print(p,"core output singular values",np.linalg.svd(D0[p+"_V"][:,D[p+"_K"]],compute_uv=False))
np.savez("/work/input_statistics.npz",R=R,Pcol=Pcol,m=m)

# Generate sequences according to the given law, independently of the weights.
def inputs(n,T,seed):
    rng=np.random.default_rng(seed); x=np.zeros((n,T,8))
    for i in range(n):
        for ch in range(3):
            t=0
            while t<T:
                length=int(rng.integers(8,49)); value=rng.integers(-64,65)/64
                x[i,t:min(t+length,T),ch]=value; t+=length
        for ch in range(3,6):
            amp=int(rng.integers(16,65))
            x[i,:,ch]=rng.integers(-amp,amp+1,size=T)/64
        t=0
        while t<T:
            if rng.random()<1/24:
                length=int(rng.integers(1,4))
                amp=int(rng.integers(32,65))*(1 if rng.random()<.5 else -1)/64
                typ=rng.random(); amp7=amp if typ<.5 else -amp if typ<.75 else 0.
                x[i,t:min(t+length,T),6]=amp
                x[i,t:min(t+length,T),7]=amp7
                t+=length
            else: t+=1
    return x
np.save("/work/validation_inputs.npy",inputs(128,256,827310))
np.save("/work/probe8.npy",np.load("/work/validation_inputs.npy")[:8])
