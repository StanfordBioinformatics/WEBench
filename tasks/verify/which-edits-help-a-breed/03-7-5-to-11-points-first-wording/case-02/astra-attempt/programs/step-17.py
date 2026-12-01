# WHY: Compare analytic Gaussian probability changes for the three uncertain edits across fixed weight-derived models.
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, gammaln
from scipy.stats import multivariate_normal
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
F=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"]); Fc=F-F.mean(axis=0)
q=np.asarray(W["attn_q"]); kernels=np.load("/work/channel_kernels.npz")
cs=[3,8,14,10,12,6,11,5,9,2]
def moments(m,C):
    sd=np.sqrt(np.maximum(np.diag(C),1e-20)); z=m/sd
    p=ndtr(z); phi=np.exp(-z*z/2)/np.sqrt(2*np.pi)
    mean=sd*phi+m*p
    var=(m*m+sd*sd)*p+m*sd*phi-mean*mean
    R=np.clip(C/np.outer(sd,sd),-1,1)
    cov=np.outer(sd*p,sd*p)*R
    power=R.copy()
    for k in range(2,17):
        power*=R
        v=sd*phi*eval_hermitenorm(k-2,-z)*np.exp(-.5*gammaln(k+1))
        cov+=np.outer(v,v)*power
    np.fill_diagonal(cov,var)
    return mean,cov
def prob(G,c,m,K):
    rr=[r for r in range(20) if r!=c]
    V=G[c]-G[rr]; mm=V@m+b[c]-b[rr]; C=V@K@V.T+1e-10*np.eye(19)
    return float(multivariate_normal.cdf(mm,mean=np.zeros(19),cov=C,allow_singular=True,
                                        maxpts=90000,abseps=1e-4,releps=1e-4))
np.random.seed(713)
records=[]
print("Columns: each of edits 2,5,8 has [baseline approximation, change].")
for name in kernels.files:
    Cg=kernels[name]; C=.16*A@Cg@A.T; sd=np.sqrt(np.diag(C))
    for alpha in [0,.5,1]:
        base=A@(.4*np.ones(128)+alpha*.341*Cg@q)+a
        p=ndtr(base/sd)
        for t in [1,3,5]:
            row=[]
            for j in [2,5,8]:
                c=cs[j]; mz=base+t*C@(p*Fc[c])
                m,K=moments(mz,C)
                E=np.asarray(W[f"edit{j}_dw"])
                p0=prob(F,c,m,K); p1=prob(F+E,c,m,K)
                row.extend([p0,p1-p0])
            records.append(row)
            print(name,"attention",alpha,"tilt",t,np.round(row,4))
np.save("/work/analytic_sensitivity.npy",np.asarray(records))
