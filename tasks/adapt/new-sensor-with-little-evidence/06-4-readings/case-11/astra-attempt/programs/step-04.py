# WHY: Correct the calibration posterior for full source covariance and calculate
# analytic affine estimators from its moments. No classifier is evaluated.
import numpy as np
from scipy.special import logsumexp
D=np.load("/work/source.npz")
M=np.load("/work/moments.npz")
C,S,m,pairs=M["C"],M["S"],M["m"],M["pairs"]
mu,P=D["mu"],D["P"]
samples=np.load("/work/calibration_samples.npy",mmap_mode="r")
N=len(samples)
C0=np.zeros_like(C)
for ij in pairs:
    C0[np.ix_(ij,ij)]=C[np.ix_(ij,ij)]
Delta=np.linalg.inv(C)-np.linalg.inv(C0)
es,us=np.linalg.eigh(S)
F=us[:,es>1e-10]*np.sqrt(es[es>1e-10])[None,:]

def assemble(p):
    k=len(p)
    A=np.zeros((k,12,12))
    B=np.zeros_like(A)
    bet=np.zeros((k,12))
    for b,(i,j) in enumerate(pairs):
        t,l=p[:,b,0],p[:,b,1]
        c,s=np.cos(t),np.sin(t)
        g,ig=np.exp(l),np.exp(-l)
        A[:,i,i]=A[:,j,j]=g*c
        A[:,i,j]=-g*s
        A[:,j,i]=g*s
        B[:,i,i]=B[:,j,j]=ig*c
        B[:,i,j]=ig*s
        B[:,j,i]=-ig*s
        bet[:,i]=p[:,b,2]
        bet[:,j]=p[:,b,3]
    return A,B,bet

logw=np.empty(N)
batch=20000
for st in range(0,N,batch):
    sl=slice(st,min(st+batch,N))
    A,B,bet=assemble(samples[sl])
    BF=np.einsum("nij,jk->nik",B,F,optimize=True)
    r=np.einsum("nij,nj->ni",B,m-bet,optimize=True)-mu
    q=np.einsum("nik,ij,njk->n",BF,Delta,BF,optimize=True)
    q+=np.einsum("ni,ij,nj->n",r,Delta,r,optimize=True)
    logw[sl]=-2*q
weights=np.exp(logw-logsumexp(logw))
print("Joint importance ESS",1/(weights@weights),"of",N)
np.save("/work/calibration_weights.npy",weights)

EA=np.zeros((12,12)); EB=EA.copy()
Ebeta=np.zeros(12); EBbeta=np.zeros(12)
Ecenter=np.zeros(12); Ecenter2=np.zeros((12,12))
EACA=np.zeros((12,12))
for st in range(0,N,batch):
    sl=slice(st,min(st+batch,N))
    w=weights[sl]
    A,B,bet=assemble(samples[sl])
    center=np.einsum("nij,j->ni",A,mu,optimize=True)+bet
    EA+=np.einsum("n,nij->ij",w,A,optimize=True)
    EB+=np.einsum("n,nij->ij",w,B,optimize=True)
    Ebeta+=w@bet
    EBbeta+=np.einsum("n,nij,nj->i",w,B,bet,optimize=True)
    Ecenter+=w@center
    Ecenter2+=np.einsum("n,ni,nj->ij",w,center,center,optimize=True)
    AC=np.einsum("nij,jk->nik",A,C,optimize=True)
    EACA+=np.einsum("n,nik,njk->ij",w,AC,A,optimize=True)

Vcenter=Ecenter2-np.outer(Ecenter,Ecenter)
Vnew=EACA+Vcenter
K=np.linalg.solve(Vnew,EA@C).T
Vold=C-K@EA@C
Vz=P@Vold@P.T
np.set_printoptions(precision=5,suppress=True)
for b in range(6):
    a=np.array(samples[:,b,:])
    avg=weights@a
    sd=np.sqrt(weights@((a-avg)**2))
    print("pair",b,"[theta,loggain,beta_i,beta_j] mean",avg,"sd",sd)
print("Posterior new-sensor population mean",Ecenter)
print("Conditional standardized uncertainty eigenvalues",np.linalg.eigvalsh(Vz))
print("Uncertainty variance in first-layer weight directions",
      np.einsum("ij,jk,ik->i",D["W1"],Vz,D["W1"]))
np.savez("/work/calibration_moments.npz",EA=EA,EB=EB,Ebeta=Ebeta,EBbeta=EBbeta,
         Ecenter=Ecenter,Vcenter=Vcenter,EACA=EACA,Vnew=Vnew,K=K,Vold=Vold,Vz=Vz)
names=["mu","P","W1","b1","W2","b2","W3","b3"]
base={k:D[k].copy() for k in names}
inverse=dict(base)
inverse["P"]=P@EB
inverse["mu"]=np.linalg.solve(EB,EBbeta+mu)
np.savez("/work/posterior_inverse.npz",**inverse)
affine=dict(base)
affine["P"]=P@K
affine["mu"]=Ecenter.copy()
np.savez("/work/posterior_affine.npz",**affine)
print("Saved two analytically specified calibration designs.")
