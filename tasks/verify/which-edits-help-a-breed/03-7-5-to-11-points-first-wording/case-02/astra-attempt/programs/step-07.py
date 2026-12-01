# WHY: Compare analytic class-direction moment models using covariance matrices derived solely from weights.
import numpy as np
from scipy.special import ndtr
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
F=np.asarray(W["fc2_w"]); Fc=F-F.mean(axis=0)
cs=[3,8,14,10,12,6,11,5,9,2]
Es=[np.asarray(W[f"edit{j}_dw"]) for j in range(10)]
C6=np.asarray(W["conv6_w"])
def relu_cov(C):
    s=np.sqrt(np.maximum(np.diag(C),1e-20)); R=np.clip(C/np.outer(s,s),-1,1)
    theta=np.arccos(R)
    return np.outer(s,s)*(np.sin(theta)+(np.pi-theta)*R-1)/(2*np.pi)
def normcov(C):
    return C/(np.trace(C)/len(C))
flat=C6.reshape(128,-1)
summed=C6.sum(axis=(2,3))
covs={"identity":np.eye(128),
      "conv6_local":normcov(relu_cov(flat@flat.T)),
      "conv6_coherent":normcov(relu_cov(summed@summed.T))}
q=np.asarray(W["attn_q"])
def scores(M):
    ans=[]
    for j,c in enumerate(cs):
        E=Es[j]; rs=[r for r in np.flatnonzero(np.linalg.norm(E,axis=1)) if r!=c]
        ans.append([E[c]@M[c], (E[c]-E[rs[0]])@M[c] if rs else np.nan])
    return np.round(ans,3)
saved={}
for name,Cg0 in covs.items():
    for mu,sigma in [(.4,.3),(.4,.6),(.7,.4)]:
        Cg=sigma*sigma*Cg0
        C=A@Cg@A.T
        std=np.sqrt(np.maximum(np.diag(C),1e-20))
        base=mu*A.sum(axis=1)+a
        p=ndtr(base/std)
        B=Fc*p[None,:]
        for t in [5,15,30]:
            means=base[None,:]+t*(B@C)
            z=means/std
            M=std*np.exp(-z*z/2)/np.sqrt(2*np.pi)+means*ndtr(z)
            key=f"{name}_{mu}_{sigma}_{t}"
            saved[key]=M
            print(key,"\n",scores(M))
np.savez("/work/weight_moment_templates.npz",**saved)
