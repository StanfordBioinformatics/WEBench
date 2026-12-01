# WHY: Integrate analytic Gaussian margin approximations from weight-derived moments; no image, activation sample, or network run is used.
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, gammaln
from scipy.stats import multivariate_normal
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
F=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"]); Fc=F-F.mean(axis=0)
cs=[3,8,14,10,12,6,11,5,9,2]
Es=[np.asarray(W[f"edit{j}_dw"]) for j in range(10)]
C6=np.asarray(W["conv6_w"]).reshape(128,-1)
Q=C6@C6.T; s=np.sqrt(np.diag(Q)); R=np.clip(Q/np.outer(s,s),-1,1)
Cg=np.outer(s,s)*(np.sqrt(np.maximum(0,1-R*R))+(np.pi-np.arccos(R))*R-1)/(2*np.pi)
Cg/=np.trace(Cg)/128
def moments(m,C):
    sd=np.sqrt(np.maximum(np.diag(C),1e-20))
    z=m/sd; p=ndtr(z); phi=np.exp(-z*z/2)/np.sqrt(2*np.pi)
    mean=sd*phi+m*p
    var=(m*m+sd*sd)*p+m*sd*phi-mean*mean
    corr=np.clip(C/np.outer(sd,sd),-1,1)
    cov=np.outer(sd*p,sd*p)*corr
    power=corr.copy()
    for k in range(2,17):
        power*=corr
        v=sd*phi*eval_hermitenorm(k-2,-z)*np.exp(-0.5*gammaln(k+1))
        cov+=np.outer(v,v)*power
    np.fill_diagonal(cov,var)
    return mean,cov
def prob(G,c,mean,cov):
    others=[r for r in range(20) if r!=c]
    V=G[c]-G[others]
    mm=V@mean+b[c]-b[others]
    CC=V@cov@V.T
    CC+=np.eye(19)*1e-10
    # This integrates a Gaussian formula, not the network's input/output mapping.
    return float(multivariate_normal.cdf(mm,mean=np.zeros(19),cov=CC,
                 allow_singular=True,maxpts=60000,abseps=2e-4,releps=2e-4))
np.random.seed(326)
for name,Cgbase,ts in [("identity",np.eye(128),[0,5,15,30]),("conv6_local",Cg,[0,1,3,5,10])]:
    C=A@(0.4**2*Cgbase)@A.T
    base=.4*A.sum(axis=1)+a
    p=ndtr(base/np.sqrt(np.diag(C)))
    for t in ts:
        out=[]; boundaries={}
        for j,c in enumerate(cs):
            mz=base+t*C@(p*Fc[c])
            mean,cov=moments(mz,C)
            p0=prob(F,c,mean,cov); p1=prob(F+Es[j],c,mean,cov)
            out.append([p0,p1-p0])
            rivals=[r for r in np.flatnonzero(np.linalg.norm(Es[j],axis=1)) if r!=c]
            if rivals:
                r=rivals[0]; v=F[c]-F[r]
                m0=v@mean+b[c]-b[r]; var=v@cov@v
                conditional=mean-(cov@v)*m0/max(var,1e-10)
                boundaries[j]=np.round([Es[j][c]@conditional,
                                       (Es[j][c]-Es[j][r])@conditional],3).tolist()
        print(name,"tilt",t,"[baseline Gaussian probability, change]")
        print(np.round(out,4))
        print("boundary target/relative shifts",boundaries)
