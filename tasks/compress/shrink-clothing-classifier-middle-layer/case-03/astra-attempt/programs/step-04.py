# WHY: Define weight-only reconstruction metrics and build fixed rank-6 starting designs.
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss
w=np.load("/work/source_weights.npz")
W1,W2,W3=[w[k] for k in ("W1","W2","W3")]
b1,b2=w["b1"],w["b2"]
n=128
scales=[0.,.75,1.5,3.]
mix=np.array([.10,.20,.40,.30])
X=W1.reshape(n,28,28)

def root(M,inverse=False):
    d,U=np.linalg.eigh((M+M.T)/2)
    d=np.maximum(d, np.max(d)*1e-10)
    return (U*(d**(-.5 if inverse else .5)))@U.T

def gate_geometry(corr, offsets):
    # A matrix-valued function of weight-row correlations and normalized offsets.
    r=np.clip(corr,-.999999,.999999)
    a=offsets[:,None]; b=offsets[None,:]
    p=ndtr(offsets)
    P=np.outer(p,p)
    nodes,weights=leggauss(48)
    for node,weight in zip(nodes,weights):
        t=.5*r*(node+1)
        denom=np.maximum(1-t*t,1e-12)
        P += weight*.5*r/(2*np.pi)*np.exp(
            -(a*a-2*a*b*t+b*b)/(2*denom))/np.sqrt(denom)
    np.fill_diagonal(P,p)
    P0=.25+np.arcsin(np.clip(corr,-1,1))/(2*np.pi)
    return .5*(P+P0)

Cs=[]; Fs=[]; ms=[]
for sig in scales:
    if sig==0:
        F1=W1
    else:
        F1=gaussian_filter(X,(0,sig,sig),mode="constant").reshape(n,784)
        axis=np.arange(-int(4*sig+.5),int(4*sig+.5)+1)
        k=np.exp(-axis*axis/(2*sig*sig)); k/=k.sum()
        F1/=np.sum(k*k)
    G=F1@F1.T
    d=np.sqrt(np.diag(G))
    R=np.clip(G/np.outer(d,d),-1,1)
    C=np.outer(d,d)/(2*np.pi)*(
        np.sqrt(np.maximum(0,1-R*R))+(np.pi-np.arccos(R))*R-1)
    m=d/np.sqrt(2*np.pi)+.5*b1
    # Robustness to the unknown magnitude of the common positive feature direction.
    C += .25*np.outer(m,m)+.02*np.mean(np.diag(C))*np.eye(n)
    G2=W2@C@W2.T
    d2=np.sqrt(np.maximum(np.diag(G2),1e-12))
    R2=np.clip(G2/np.outer(d2,d2),-1,1)
    offset=(W2@m+b2)/d2
    P=gate_geometry(R2,offset)
    # Normalize pairwise class contrasts by their weight-derived geometric scale.
    contrasts=[]; energy=[]
    for i in range(10):
        for j in range(i):
            v=W3[i]-W3[j]
            contrasts.append(v)
            energy.append(v@G2@v)
    contrasts=np.array(contrasts)
    energy=np.array(energy)
    pairweight=1/np.sqrt(np.maximum(energy,.1*np.median(energy)))
    pairweight/=pairweight.mean()
    Q=(contrasts.T*pairweight)@contrasts/10
    F=Q*P+.05*np.diag(np.diag(Q))
    ev=np.linalg.eigvalsh(F)
    print("scale",sig,"metric eigenvalue range",ev[[0,-1]],
          "offset range",np.quantile(offset,[.1,.5,.9]))
    Cs.append(C); Fs.append(F); ms.append(m)
Cs=np.array(Cs); Fs=np.array(Fs); ms=np.array(ms)
np.savez("/work/weight_metrics.npz",C=Cs,F=Fs,m=ms,mix=mix)

U,s,Vt=np.linalg.svd(W2,full_matrices=False)
A=U[:,:6]*np.sqrt(s[:6]); B=np.sqrt(s[:6])[:,None]*Vt[:6]
np.savez("/work/plain_svd.npz",A=A,B=B,b2p=b2)

C=np.einsum("s,sij->ij",mix,Cs)
F=np.einsum("s,sij->ij",mix,Fs)
m=np.einsum("s,si->i",mix,ms)
C+=np.einsum("s,si,sj->ij",mix,ms-m,ms-m)
Cr,Fr=root(C),root(F)
Ci,Fi=root(C,True),root(F,True)
U,s,Vt=np.linalg.svd(Fr@W2@Cr,full_matrices=False)
A=Fi@(U[:,:6]*np.sqrt(s[:6]))
B=(np.sqrt(s[:6])[:,None]*Vt[:6])@Ci
bp=b2+(W2-A@B)@m
np.savez("/work/weighted_svd.npz",A=A,B=B,b2p=bp)
print("weighted spectrum:",np.round(s[:16],4))
print("rank6 weighted energy:",np.sum(s[:6]**2)/np.sum(s**2))
