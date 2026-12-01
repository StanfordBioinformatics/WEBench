# WHY: Incorporate full source covariance into sensor-parameter integration and derive
# an affine minimum-mean-square reconstruction from moments, without running any network.
import numpy as np
from scipy.special import logsumexp

D=np.load("/work/source_arrays.npz")
M=np.load("/work/moments.npz")
pars=np.load("/work/calibration_draws.npz")["parameters"]
C=M["C"]; m=M["mean"]; n=int(M["n"]); T=(n-1)*M["S"]
mu=D["mu"]; planes=M["planes"]; N=len(pars)
Q=np.linalg.inv(C); Qblock=np.zeros_like(Q)
for ij in planes:
    Qblock[np.ix_(ij,ij)]=np.linalg.inv(C[np.ix_(ij,ij)])
Qdiff=Q-Qblock

def matrices(p):
    ns=len(p)
    A=np.zeros((ns,12,12)); B=np.zeros_like(A); beta=np.zeros((ns,12))
    for b,(i,j) in enumerate(planes):
        th=p[:,b,0]; g=np.exp(p[:,b,1]); co=np.cos(th); si=np.sin(th)
        A[:,i,i]=A[:,j,j]=g*co
        A[:,i,j]=-g*si; A[:,j,i]=g*si
        B[:,i,i]=B[:,j,j]=co/g
        B[:,i,j]=si/g; B[:,j,i]=-si/g
        beta[:,i]=p[:,b,2]; beta[:,j]=p[:,b,3]
    return A,B,beta

chunk=10000
logw=np.empty(N)
for start in range(0,N,chunk):
    end=min(N,start+chunk)
    A,B,beta=matrices(pars[start:end])
    sc=B@T@B.transpose(0,2,1)
    dm=np.einsum("nij,nj->ni",B,m-beta)-mu
    logw[start:end]=(-0.5*np.einsum("ij,nji->n",Qdiff,sc)
                    -0.5*n*np.einsum("ni,ij,nj->n",dm,Qdiff,dm,optimize=True))
logw-=logsumexp(logw)
w=np.exp(logw)
print("importance effective sample size:",1/(w@w),"of",N)

EA=np.zeros((12,12)); EB=np.zeros((12,12)); Ebeta=np.zeros(12)
Ev=np.zeros(12); Evv=np.zeros((12,12)); ESigma=np.zeros((12,12)); EBbeta=np.zeros(12)
for start in range(0,N,chunk):
    end=min(N,start+chunk); wc=w[start:end]
    A,B,beta=matrices(pars[start:end])
    v=np.einsum("nij,j->ni",A,mu)+beta
    EA+=np.einsum("n,nij->ij",wc,A)
    EB+=np.einsum("n,nij->ij",wc,B)
    Ebeta+=wc@beta
    Ev+=wc@v
    Evv+=np.einsum("n,ni,nj->ij",wc,v,v,optimize=True)
    ESigma+=np.einsum("n,nij->ij",wc,A@C@A.transpose(0,2,1))
    EBbeta+=wc@np.einsum("nij,nj->ni",B,beta)
Cyy=ESigma+Evv-np.outer(Ev,Ev)
Cxy=C@EA.T
L=np.linalg.solve(Cyy,Cxy.T).T
Cerr=C-L@Cxy.T
Cerr=(Cerr+Cerr.T)/2
Vz=D["P"]@Cerr@D["P"].T
print("predicted new-sensor population mean:",Ev)
print("whitened reconstruction-error eigenvalues:",np.linalg.eigvalsh(Vz))
print("mean whitened squared reconstruction error:",np.trace(Vz))
print("first-layer reconstruction variance range:",
      np.diag(D["W1"]@Vz@D["W1"].T).min(),
      np.diag(D["W1"]@Vz@D["W1"].T).max())
for b in range(6):
    th=pars[:,b,0]; order=np.argsort(th); cw=np.cumsum(w[order])
    qs=np.degrees(th[order[np.searchsorted(cw,[.05,.5,.95])]])
    print("pair",b,"angle 5/50/95% deg",qs,
          "P(theta>0)",w[th>0].sum(),
          "E[g]",w@np.exp(pars[:,b,1]),
          "E[beta]",w@pars[:,b,2:])

keys=["mu","P","W1","b1","W2","b2","W3","b3"]
base={k:D[k].copy() for k in keys}
a={k:v.copy() for k,v in base.items()}
a["mu"]=Ev.copy()
a["P"]=D["P"]@L
np.savez("/work/affine_moment.npz",**a)
a={k:v.copy() for k,v in base.items()}
a["mu"]=np.linalg.solve(EB,mu+EBbeta)
a["P"]=D["P"]@EB
np.savez("/work/mean_inverse.npz",**a)
np.savez("/work/full_calibration.npz",weights=w,EA=EA,EB=EB,Ebeta=Ebeta,
         mean=Ev,Cyy=Cyy,Cxy=Cxy,L=L,Cerr=Cerr,Vz=Vz,EBbeta=EBbeta)
print("Saved two analytic calibration candidates; neither has been behaviorally tested.")
