# WHY: Construct weight-space Gram metrics and compare their marginal scales with stored BN variances.
# These are matrix calculations on weights, not hidden activations for any input.
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
from scipy.optimize import nnls
D=np.load("/work/folded.npz")
F=D["F"]; A=D["A"]
g5=np.asarray(W["bn5_gamma"],float); b5=np.asarray(W["bn5_beta"],float)
t5=b5/g5
phi5=np.exp(-t5*t5/2)/np.sqrt(2*np.pi)
mu5=g5*phi5+b5*ndtr(t5)
var5=(g5*g5+b5*b5)*ndtr(t5)+b5*g5*phi5-mu5*mu5
F5=np.asarray(W["conv5_w"],float).reshape(128,-1)
F5=F5/np.linalg.norm(F5,axis=1)[:,None]
G5=np.clip(F5@F5.T,-1,1)
K5=np.zeros((128,128))
for p in range(1,33):
    al=ndtr(t5) if p==1 else phi5*eval_hermitenorm(p-2,-t5)/np.sqrt(factorial(p))
    K5+=np.outer(g5*al,g5*al)*G5**p
K5[np.diag_indices(128)]=var5
print("K5 min eigenvalue",np.linalg.eigvalsh(K5)[0])
gam=np.asarray(W["bn6_gamma"],float)
H=F/gam[:,None]
E=F.reshape(128,128,7)
idx=np.arange(7)
rhos=[0.,.25,.5,.75,.9,.99,1.]
templates=[]; marg=[]; names=[]
for name,K in [("diagonal",np.diag(var5)),("filterGram",K5)]:
    for rho in rhos:
        S=rho**np.abs(idx[:,None]-idx[None,:])
        Q=np.kron(K,S)
        R=F@Q@F.T
        diag=np.diag(R)/(gam*gam)
        templates.append(Q); marg.append(diag); names.append((name,rho))
        norm=R/np.sqrt(np.outer(np.diag(R),np.diag(R)))
        ev=np.linalg.eigvalsh(norm)[::-1]
        print(name,rho,"variance ratio mean/std",round(diag.mean(),4),round(diag.std(),4),
              "marginal pattern corr",round(np.corrcoef(np.diag(R),gam*gam)[0,1],4),
              "Gram rank12 energy",round(ev[:12].sum()/ev.sum(),4))
# A nonnegative combination is chosen solely to reconcile stored weight statistics.
M=np.asarray(marg).T
reg=.015
prior=np.zeros(len(names))
prior[names.index(("filterGram",.75))]=1.
coef,_=nnls(np.vstack([M,np.sqrt(reg)*np.eye(len(names))]),
            np.r_[np.ones(128),np.sqrt(reg)*prior])
Q=sum(c*q for c,q in zip(coef,templates))
R0=H@Q@H.T
R=R0/np.sqrt(np.outer(np.diag(R0),np.diag(R0)))
R=(R+R.T)/2
print("Metric coefficients",[(name,round(c,5)) for name,c in zip(names,coef) if c>1e-6])
print("Stored marginal relative rms",np.sqrt(np.mean((M@coef-1)**2)))
print("Metric eigenvalues",np.linalg.eigvalsh(R)[::-1][:24])
for name,Ri in [("raw",H@H.T),("statistic",R)]:
    Ri=Ri/np.sqrt(np.outer(np.diag(Ri),np.diag(Ri)))
    ev,U=np.linalg.eigh(Ri); order=np.argsort(ev)[::-1]
    ev=ev[order]; U=U[:,order]
    Z=U*np.sqrt(np.maximum(ev,0))[None,:]
    T=(A*(gam*ndtr(W["bn6_beta"]/gam))[None,:])@Z
    s=np.linalg.svd(T,compute_uv=False)
    print(name,"linear tensor rank12 energy",np.sum(s[:12]**2)/np.sum(s**2),
          "source Gram extrema",Ri.min(),Ri.max())
np.savez("/work/weight_metric.npz",R=R,Q=Q,K5=K5,var5=var5,mu5=mu5,
         gamma=gam,beta=np.asarray(W["bn6_beta"],float),H=H,
         e=(D["b"]-W["bn6_beta"])/gam,coef=coef)
