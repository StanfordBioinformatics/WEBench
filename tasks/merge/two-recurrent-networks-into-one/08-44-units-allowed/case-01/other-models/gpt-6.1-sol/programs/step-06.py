# WHY: Generate inputs from the stated public law, and inspect nonlinear weights for an analytic sensitivity model.
import numpy as np
from scipy.linalg import svdvals
D=np.load("/work/sources.npz"); L=np.load("/work/linear_analysis.npz")
rng=np.random.default_rng(20260117)
def inputs(n,T):
    x=np.zeros((n,T,8),dtype=np.float64)
    for i in range(n):
        for c in range(3):
            t=0
            while t<T:
                length=int(rng.integers(8,49))
                x[i,t:min(t+length,T),c]=rng.integers(-64,65)/64
                t+=length
        for c in range(3,6):
            a=int(rng.integers(16,65))
            x[i,:,c]=rng.integers(-a,a+1,T)/64
        t=0
        while t<T:
            if rng.random()<1/24:
                length=int(rng.integers(1,4))
                a=int(rng.integers(32,65))/64*(1 if rng.random()<.5 else -1)
                u=rng.random()
                b=a if u<.5 else (-a if u<.75 else 0)
                x[i,t:min(t+length,T),6]=a
                x[i,t:min(t+length,T),7]=b
                t+=length
            else:
                t+=1
    return x
np.save("/work/probe.npy", inputs(8,256))
np.save("/work/validation.npy", inputs(96,256))
for p in ["A","B"]:
    N=L[p+"_N"]
    wh=D[p+"_W_hh"].reshape(3,64,64)[:,N][:,:,N]
    J=.5*np.eye(16)+.25*wh[2]
    vn=D[p+"_V"][:,N]
    print(p, "nonlinear recurrent spectral radii:", [max(abs(np.linalg.eigvals(w))) for w in wh])
    print("surrogate recurrent radius",max(abs(np.linalg.eigvals(J))))
    print("nonlinear readout column norms",np.linalg.norm(vn,axis=0))
    print("nonlinear recurrent candidate row norms",np.linalg.norm(wh[2],axis=1))
