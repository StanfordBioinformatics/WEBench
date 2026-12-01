# WHY: Construct and inspect weight-derived filter metrics, without inputs or network execution.
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
W=np.load("/work/weights.npz"); D=np.load("/work/folded.npz")
A,b,F=D["A"],D["b"],D["F"]
gamma=np.asarray(W["bn6_gamma"],float); beta=np.asarray(W["bn6_beta"],float)
Q=A/gamma[:,None]; qb=(b-beta)/gamma
def corr(G):
    d=np.sqrt(np.maximum(np.diag(G),1e-20))
    return G/np.outer(d,d)
V5=np.asarray(W["conv5_w"],float).reshape(128,-1)
R5=corr(V5@V5.T)
g5=np.asarray(W["bn5_gamma"],float); t5=np.asarray(W["bn5_beta"],float)/g5
phi=np.exp(-t5*t5/2)/np.sqrt(2*np.pi)
mean5=g5*(phi+t5*ndtr(t5))
var5=g5*g5*((1+t5*t5)*ndtr(t5)+t5*phi)-mean5*mean5
C5=np.outer(g5*ndtr(t5),g5*ndtr(t5))*R5
for n in range(2,13):
    cn=g5*phi*eval_hermitenorm(n-2,-t5)/np.sqrt(factorial(n))
    C5+=np.outer(cn,cn)*R5**n
C5+=np.diag(var5-np.diag(C5))
Q3=Q.reshape(128,128,7)
CF=corr(F.T@F); ix=np.triu_indices(128,1)
metrics={}
metrics["euclidean"]=corr(Q@Q.T)
for rho in [0.0,0.5,0.8]:
    T=rho**np.abs(np.arange(7)[:,None]-np.arange(7)[None,:])
    G=np.einsum("ict,cd,tu,jdu->ij",Q3,C5,T,Q3,optimize=True)
    name=f"conv5_rho{rho}"
    metrics[name]=corr(G)
    print(name,"BN-normalized predicted variance quantiles",
          np.round(np.quantile(np.diag(G),[0,.1,.5,.9,1]),3))
for name,R in metrics.items():
    ev=np.linalg.eigvalsh(R)[::-1]
    print(name,"incoming/outgoing weight cosine alignment",np.corrcoef(R[ix],CF[ix])[0,1],
          "top eigenvalues",np.round(ev[:15],3),
          "top20 fraction",ev[:20].sum()/ev.sum())
np.savez("/work/geometry.npz", Q=Q,qb=qb,gamma=gamma,beta=beta,C5=C5,**metrics)
