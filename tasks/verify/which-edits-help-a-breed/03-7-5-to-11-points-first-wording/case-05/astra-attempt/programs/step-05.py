# WHY: Compute analytic kernels from weight rows and compare edit directions; no input or activation is evaluated.
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss
F=np.asarray(W["fc1_w"]); fb=np.asarray(W["fc1_b"])
A=np.asarray(W["fc2_w"]); Ac=A-A.mean(axis=0)
targets=[16,19,14,17,15,12,0,2,11,13]
for i in range(1,7):
    V=np.asarray(W[f"conv{i}_w"]).reshape(len(W[f"conv{i}_b"]),-1)
    b=np.asarray(W[f"conv{i}_b"])
    print("conv",i,"norm q",np.round(np.quantile(np.linalg.norm(V,axis=1),[0,.25,.5,.75,1]),3),
          "bias q",np.round(np.quantile(b,[0,.25,.5,.75,1]),3),
          "sum q",np.round(np.quantile(V.sum(axis=1),[0,.25,.5,.75,1]),3))
q=np.asarray(W["attn_q"])
print("attention q norm,min,max,sum",np.linalg.norm(q),q.min(),q.max(),q.sum())
G=F@F.T
n=np.sqrt(np.diag(G))
rho=np.clip(G/np.outer(n,n),-.999999,.999999)
zz,ww=leggauss(32)
def kernel(m,s):
    mu=m*F.sum(axis=1)+fb
    sig=s*n
    t=mu/sig
    p=ndtr(t); ph=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    mean=sig*ph+mu*p
    cov=rho*np.outer(p,p)
    for z,w in zip(zz,ww):
        u=rho*(z+1)/2
        den=1-u*u
        denpdf=np.exp(-(t[:,None]**2+t[None,:]**2-2*u*t[:,None]*t[None,:])/(2*den))/(2*np.pi*np.sqrt(den))
        cov += (rho/2)*w*(rho-u)*denpdf
    cov *= np.outer(sig,sig)
    np.fill_diagonal(cov,(sig*sig+mu*mu)*p+mu*sig*ph-mean*mean)
    return mean,cov
for m,s in [(0,.5),(.4,.25),(.4,.5),(.4,1),(.8,.5),(.8,1),(.8,2),(1.2,1),(1.2,2)]:
    mean,C=kernel(m,s)
    print("\nKERNEL m,s",m,s)
    for j,c in enumerate(targets):
        D=np.asarray(W[f"edit{j}_dw"])
        scores=[]
        for r in np.flatnonzero(np.linalg.norm(D,axis=1)):
            d=D[r]
            scores.append((int(r),round(d@mean,4),round(d@C@Ac[c],4),round(d@(mean+C@Ac[c]),4)))
        print(j,scores)
np.savez("/work/head_kernel_base.npz",F=F,fb=fb,A=A,targets=np.array(targets))
