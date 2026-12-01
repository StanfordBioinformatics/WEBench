# WHY: Incorporate full source covariance by likelihood-ratio integration of sensor moments,
# then derive the minimum-mean-square affine source-coordinate estimate analytically.
import numpy as np
from scipy.special import logsumexp

D=np.load("/work/source_arrays.npz")
M=np.load("/work/moments.npz")
H=np.load("/work/pair_sensor_samples.npz")
C=M["C"]; m=M["mean"]; S=M["cov"]; planes=M["planes"]
mu=D["mu"]; n=4
theta=H["theta"]; q=H["loggain"]; beta=H["beta"]
N=len(theta)
Q=np.linalg.inv(C)
Qblock=np.zeros_like(C)
for idx in planes:
    Qblock[np.ix_(idx,idx)]=np.linalg.inv(C[np.ix_(idx,idx)])
Qdelta=Q-Qblock
ev,U=np.linalg.eigh((n-1)*S)
F=U[:,ev>1e-10]*np.sqrt(ev[ev>1e-10])
logw=np.empty(N)

def matrices(lo,hi,inverse=False):
    t=theta[lo:hi]; qq=q[lo:hi]
    g=np.exp(-qq if inverse else qq)
    co=g*np.cos(t); si=g*np.sin(-t if inverse else t)
    out=np.zeros((hi-lo,12,12))
    for b,(i,j) in enumerate(planes):
        out[:,i,i]=co[:,b]; out[:,i,j]=-si[:,b]
        out[:,j,i]=si[:,b]; out[:,j,j]=co[:,b]
    return out

for lo in range(0,N,10000):
    hi=min(N,lo+10000)
    Ai=matrices(lo,hi,True)
    V=Ai@F
    e=np.einsum("nij,nj->ni",Ai,m-beta[lo:hi])-mu
    logw[lo:hi]=-0.5*(np.einsum("nik,ij,njk->n",V,Qdelta,V)
                      +n*np.einsum("ni,ij,nj->n",e,Qdelta,e))
logw-=logsumexp(logw)
w=np.exp(logw)
print("Importance effective sample size",1/np.dot(w,w),"of",N)
EA=np.zeros((12,12)); EAi=np.zeros((12,12))
Ev=np.zeros(12); Evv=np.zeros((12,12)); EACAT=np.zeros((12,12))
Ebeta=np.zeros(12); EAibeta=np.zeros(12)
for lo in range(0,N,10000):
    hi=min(N,lo+10000); ww=w[lo:hi]
    A=matrices(lo,hi); Ai=matrices(lo,hi,True)
    v=np.einsum("nij,j->ni",A,mu)+beta[lo:hi]
    EA+=np.einsum("n,nij->ij",ww,A)
    EAi+=np.einsum("n,nij->ij",ww,Ai)
    Ev+=ww@v
    Evv+=np.einsum("n,ni,nj->ij",ww,v,v)
    EACAT+=np.einsum("n,nij,jk,nlk->il",ww,A,C,A,optimize=True)
    Ebeta+=ww@beta[lo:hi]
    EAibeta+=np.einsum("n,nij,nj->i",ww,Ai,beta[lo:hi])
Vcenter=Evv-np.outer(Ev,Ev)
Vnew=EACAT+Vcenter
B=np.linalg.solve(Vnew,EA@C).T
P=D["P"]
R=np.eye(12)-P@C@EA.T@np.linalg.solve(Vnew,EA@C@P.T)
R=(R+R.T)/2
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("posterior mean new-sensor center",Ev)
print("center posterior standard deviations",np.sqrt(np.diag(Vcenter)))
print("residual standardized-coordinate uncertainty eigenvalues",np.linalg.eigvalsh(R))
for b,idx in enumerate(planes):
    t=theta[:,b]; g=np.exp(q[:,b])
    mt=w@t; st=np.sqrt(w@(t-mt)**2)
    zc=w@np.cos(t); zs=w@np.sin(t)
    angle=np.arctan2(zs,zc)
    print("pair",b,"angle mean/sd deg",np.rad2deg([mt,st]),
          "circular mean deg",np.rad2deg(angle),"concentration",np.hypot(zc,zs),
          "P(theta<0)",w@(t<0),
          "gain",w@g,"beta",Ebeta[idx])
np.savez("/work/sensor_posterior_moments.npz",weights=w,
         EA=EA,EAi=EAi,center=Ev,center_cov=Vcenter,reading_cov=Vnew,
         Ebeta=Ebeta,EAibeta=EAibeta,B=B,residual_cov=R,EACAT=EACAT)
