# WHY: Complete the already specified mean-preserving factorizations after
# fixing a NumPy API compatibility issue; no behavioral measurements are used.
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss
from pathlib import Path

f=np.load("/work/source_arrays.npz")
s=np.load("/work/summaries.npz")
W0,b,M,L=(f[k] for k in ["W","b","M","L"])
m,C,Cd=(s[k] for k in ["mean","covariance","decoder_covariance"])
v=np.maximum(.8*np.diag(C)+.2*np.diag(Cd),1e-5)
scale=np.sqrt(v/np.maximum(np.diag(Cd),1e-12))
Cprior=.8*(scale[:,None]*Cd*scale[None,:])+.2*np.diag(v)
Cblend=.5*C+.5*Cprior
Cprior+=1e-6*np.eye(64)
Cblend+=1e-6*np.eye(64)
G=M.T@M+(8/np.exp(2))*(L.T@L)
Hind=.25*(G+np.diag(np.diag(G)))

def gate_metric(cov):
    T=W0@cov@W0.T
    sd=np.sqrt(np.maximum(np.diag(T),1e-15))
    t=(W0@m+b)/sd
    rho=np.clip(T/np.outer(sd,sd),-1,1)
    A,B=t[:,None],t[None,:]
    p=ndtr(t)
    out=np.outer(p,p)
    nodes,weights=leggauss(96)
    theta=np.arcsin(rho)
    for node,weight in zip(nodes,weights):
        th=theta*(node+1)/2
        sn,cs=np.sin(th),np.cos(th)
        out+=theta*weight/2*np.exp(-(A*A-2*sn*A*B+B*B)/(2*cs*cs))/(2*np.pi)
    np.fill_diagonal(out,p)
    H=G*((out+out.T)/2)+.1*np.diag(np.diag(G))
    return (H+H.T)/2

def roots(A):
    ev,E=np.linalg.eigh((A+A.T)/2)
    ev=np.maximum(ev,ev.max()*1e-12)
    return (E*np.sqrt(ev))@E.T,(E/np.sqrt(ev))@E.T

Hgate=gate_metric(Cblend)
Hprior=gate_metric(Cprior)
for name,cov,H in [("gate_mean",Cblend,Hgate),("prior_gate_mean",Cprior,Hprior)]:
    hs,hi=roots(H)
    cs,ci=roots(cov+np.outer(m,m))
    F=hs@W0@cs
    q=hs@W0@m
    q/=np.linalg.norm(q)
    r=q@F
    u,z,vt=np.linalg.svd(F-np.outer(q,r),full_matrices=False)
    U=hi@np.column_stack([q,u[:,:31]*np.sqrt(z[:31])])
    V=np.vstack([r,np.sqrt(z[:31,None])*vt[:31]])@ci
    q2,r2=np.linalg.qr(U,mode="reduced")
    u2,z2,vt2=np.linalg.svd(r2@V,full_matrices=False)
    U=(q2@u2)*np.sqrt(z2)
    V=np.sqrt(z2[:,None])*vt2
    np.savez("/work/"+name+".npz",U=U.astype(np.float64),V=V.astype(np.float64))
    E=U@V-W0
    print(name,"weight error",np.linalg.norm(E),
          "mean preservation error",np.linalg.norm(E@m),
          "prior sensitivity proxy",np.trace(Hprior@E@(Cprior+np.outer(m,m))@E.T),
          "blend sensitivity proxy",np.trace(Hprior@E@(Cblend+np.outer(m,m))@E.T))
np.savez("/work/design_metrics.npz",Cprior=Cprior,Cblend=Cblend,G=G,
         Hind=Hind,Hgate=Hgate,Hprior=Hprior)
Path("/work/designs.txt").write_text("\n".join(
    ["svd","input","head","gate","gate_mean","prior_gate_mean"]))
print("Completed",Path("/work/designs.txt").read_text().splitlines())
