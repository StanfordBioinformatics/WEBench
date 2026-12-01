# WHY: Use all covariance entries to reweight the bounded sensor posterior,
# then derive affine maps from sensor moments, not network behavior.
import numpy as np
from scipy.special import logsumexp

w=np.load("/work/source_copy.npz")
st=np.load("/work/stats.npz")
p=np.load("/work/posterior_independent.npz")
theta,lg,beta=p["theta"],p["loggain"],p["beta"]
C,S,m=st["C"],st["S"],st["m"]
mu=w["mu"]; planes=w["planes"].astype(int)
N=len(theta)
Dinv=np.zeros((12,12))
for ix in planes:
    Dinv[np.ix_(ix,ix)]=np.linalg.inv(C[np.ix_(ix,ix)])
delta=np.linalg.inv(C)-Dinv
logwt=np.empty(N)

def matrices(t,l):
    A=np.zeros((len(t),12,12))
    B=np.zeros_like(A)
    for b,(i,j) in enumerate(planes):
        co,si=np.cos(t[:,b]),np.sin(t[:,b])
        g=np.exp(l[:,b])
        A[:,i,i]=A[:,j,j]=g*co
        A[:,i,j]=-g*si; A[:,j,i]=g*si
        B[:,i,i]=B[:,j,j]=co/g
        B[:,i,j]=si/g; B[:,j,i]=-si/g
    return A,B

for start in range(0,N,5000):
    sl=slice(start,min(start+5000,N))
    A,B=matrices(theta[sl],lg[sl])
    v=np.einsum("nij,nj->ni",B,m-beta[sl])-mu
    T=B@S@B.transpose(0,2,1)
    logwt[sl]=-4*(np.einsum("ij,nji->n",delta,T)
                    +np.einsum("ni,ij,nj->n",v,delta,v))
wt=np.exp(logwt-logsumexp(logwt))
ess=1/np.sum(wt**2)
print("Full-covariance importance ESS:",ess,"out of",N)
print("Largest normalized weight:",wt.max())

def wquantile(x,qs):
    ii=np.argsort(x)
    return np.interp(qs,np.cumsum(wt[ii]),x[ii])

for b,ix in enumerate(planes):
    print("pair",b,
          "angle quantiles degrees",np.rad2deg(wquantile(theta[:,b],[.025,.25,.5,.75,.975])),
          "E(g)",wt@np.exp(lg[:,b]),
          "E(beta)",wt@beta[:,ix],
          "P(angle>0)",wt@(theta[:,b]>0))
    if b==3:
        for branch in [theta[:,b]<0,theta[:,b]>0]:
            bw=wt*branch; bw/=bw.sum()
            print("  branch mean angle/gain/beta",
                  np.rad2deg(bw@theta[:,b]),bw@np.exp(lg[:,b]),bw@beta[:,ix])

EA=np.zeros((12,12)); EB=np.zeros((12,12))
Et=np.zeros(12); Ett=np.zeros((12,12))
EK=np.zeros((12,12)); EBbeta=np.zeros(12)
for start in range(0,N,5000):
    sl=slice(start,min(start+5000,N))
    A,B=matrices(theta[sl],lg[sl]); ww=wt[sl]
    t=np.einsum("nij,j->ni",A,mu)+beta[sl]
    EA+=np.einsum("n,nij->ij",ww,A)
    EB+=np.einsum("n,nij->ij",ww,B)
    Et+=ww@t
    Ett+=np.einsum("n,ni,nj->ij",ww,t,t)
    EK+=np.einsum("n,nij->ij",ww,A@C@A.transpose(0,2,1))
    EBbeta+=np.einsum("n,nij,nj->i",ww,B,beta[sl])

Vt=Ett-np.outer(Et,Et)
Y=EK+Vt
L=C@EA.T@np.linalg.inv(Y)
V=C-L@EA@C
V=(V+V.T)/2
print("Posterior predictive sensor mean:",Et)
print("Offset-induced mean uncertainty SD:",np.sqrt(np.diag(Vt)))
print("Conditional linear residual variance in whitened coordinates:",
      np.diag(w["P"]@V@w["P"].T))
print("Residual variance eigenvalues in whitened coordinates:",
      np.linalg.eigvalsh(w["P"]@V@w["P"].T))
print("Mean-inverse correction center:",np.linalg.solve(EB,mu+EBbeta))

np.savez("/work/posterior_full.npz",logwt=logwt,weights=wt,
         EA=EA,EB=EB,Et=Et,Vt=Vt,EK=EK,EBbeta=EBbeta,Y=Y,L=L,V=V)
keys=("mu","P","W1","b1","W2","b2","W3","b3")
net={k:w[k].copy() for k in keys}
net["mu"]=Et
net["P"]=w["P"]@L
np.savez("/work/candidate_moment.npz",**net)
net["mu"]=np.linalg.solve(EB,mu+EBbeta)
net["P"]=w["P"]@EB
np.savez("/work/candidate_mean_inverse.npz",**net)
