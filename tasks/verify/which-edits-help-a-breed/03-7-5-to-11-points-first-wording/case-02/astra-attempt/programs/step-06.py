# WHY: Compute weight-only template alignments and analytic rectified-Gaussian moments, not input-specific activations.
import numpy as np
from scipy.special import ndtr
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
F=np.asarray(W["fc2_w"]); Fc=F-F.mean(axis=0)
cs=[3,8,14,10,12,6,11,5,9,2]
Es=[np.asarray(W[f"edit{j}_dw"]) for j in range(10)]
def scores(templates):
    ans=[]
    for j,c in enumerate(cs):
        e=Es[j]; m=templates[c] if templates.ndim==2 else templates
        rs=[r for r in np.flatnonzero(np.linalg.norm(e,axis=1)) if r!=c]
        ans.append((e[c]@m, (e[c]-e[rs[0]])@m if rs else np.nan))
    return np.round(ans,4)
print("Rows of each table are edits; columns are target shift and shift relative to changed rival.")
for t in [0,2,5,10,20,40]:
    M=np.exp(t*Fc)
    M/=M.mean(axis=1,keepdims=True)
    print("exponential classifier template t=",t,"\n",scores(M))
for mu,sig in [(0.3,0.3),(0.4,0.3),(0.4,0.5),(0.6,0.3),(0.6,0.6),(0.8,0.4)]:
    mean=mu*A.sum(axis=1)+a
    std=sig*np.linalg.norm(A,axis=1)
    z=mean/std
    m=std*np.exp(-z*z/2)/np.sqrt(2*np.pi)+mean*ndtr(z)
    print("rectified Gaussian moment mu,sigma=",mu,sig,"\n",scores(m))
    for t in [5,15,30]:
        # Exponential tilting of independent rectified Gaussian coordinates.
        tt=t*Fc
        B=mean[None,:]+tt*std[None,:]**2
        Z=B/std[None,:]
        logscale=tt*mean[None,:]+0.5*(tt*std[None,:])**2
        scale=np.exp(np.clip(logscale,-700,700))
        den=ndtr(-z)[None,:]+scale*ndtr(Z)
        num=scale*(B*ndtr(Z)+std[None,:]*np.exp(-Z*Z/2)/np.sqrt(2*np.pi))
        tilted=num/den
        print("  tilt",t,"\n",scores(tilted))
