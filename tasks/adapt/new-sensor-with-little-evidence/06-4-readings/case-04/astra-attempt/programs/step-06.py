# WHY: Combine pairwise calibration integrals with the full source covariance, using only data summary statistics.
import numpy as np
from scipy.special import ndtr, ndtri, logsumexp

s=np.load("/work/source.npz")
e=np.load("/work/evidence.npz")
d=np.load("/work/data_moments.npz")
q=np.load("/work/calibration_grids.npz")
C=e["C"]; planes=e["planes"].astype(int)
m=d["mean"]; T=d["scatter"]; n=int(d["n"])
rng=np.random.default_rng(31877)
N=240000
theta=np.empty((N,6)); logs=np.empty((N,6)); beta=np.empty((N,12))
for k,ij in enumerate(planes):
    ids=rng.choice(len(q["theta"]),N,p=q[f"q{k}"])
    th=q["theta"][ids]; lg=q["loggain"][ids]; gain=np.exp(lg)
    theta[:,k]=th; logs[:,k]=lg
    a=np.empty((N,2,2))
    a[:,0,0]=gain*np.cos(th); a[:,0,1]=-gain*np.sin(th)
    a[:,1,0]=gain*np.sin(th); a[:,1,1]=gain*np.cos(th)
    center=m[ij]-a@s["mu"][ij]
    v=(a@C[np.ix_(ij,ij)]@a.transpose(0,2,1))/n
    sd0=np.sqrt(v[:,0,0])
    slope=v[:,1,0]/v[:,0,0]
    sd1=np.sqrt(v[:,1,1]-v[:,1,0]**2/v[:,0,0])
    lo0=ndtr((-1.5-center[:,0])/sd0)
    hi0=ndtr((1.5-center[:,0])/sd0)
    bb=np.empty((N,2))
    pending=np.arange(N)
    rounds=0
    while len(pending):
        j=pending
        b0=center[j,0]+sd0[j]*ndtri(lo0[j]+rng.random(len(j))*(hi0[j]-lo0[j]))
        cm=center[j,1]+slope[j]*(b0-center[j,0])
        lo1=ndtr((-1.5-cm)/sd1[j])
        hi1=ndtr((1.5-cm)/sd1[j])
        accept=rng.random(len(j))<(hi1-lo1)
        jj=j[accept]
        bb[jj,0]=b0[accept]
        bb[jj,1]=cm[accept]+sd1[jj]*ndtri(lo1[accept]+rng.random(len(jj))*(hi1[accept]-lo1[accept]))
        pending=j[~accept]
        rounds+=1
        if rounds>10000:
            raise RuntimeError("Unexpectedly slow truncated-normal sampler")
    beta[:,ij]=bb
    print("plane",k,"sampling rounds",rounds)

Cbi=np.zeros((12,12))
for ij in planes:
    Cbi[np.ix_(ij,ij)]=np.linalg.inv(C[np.ix_(ij,ij)])
Delta=np.linalg.inv(C)-Cbi
ev,V=np.linalg.eigh(T)
H=V[:,ev>1e-9]*np.sqrt(ev[ev>1e-9])
logw=np.empty(N)
for st in range(0,N,10000):
    en=min(st+10000,N); L=en-st
    B=np.zeros((L,12,12))
    for k,(i,j) in enumerate(planes):
        g=np.exp(-logs[st:en,k]); co=np.cos(theta[st:en,k]); si=np.sin(theta[st:en,k])
        B[:,i,i]=g*co; B[:,i,j]=g*si
        B[:,j,i]=-g*si; B[:,j,j]=g*co
    BH=B@H
    dm=np.einsum("nij,nj->ni",B,m-beta[st:en])-s["mu"]
    logw[st:en]=-.5*(np.einsum("nik,ij,njk->n",BH,Delta,BH)+n*np.einsum("ni,ij,nj->n",dm,Delta,dm))
w=np.exp(logw-logsumexp(logw))
print("importance effective sample size",1/np.sum(w*w),"of",N)
np.set_printoptions(precision=4,suppress=True)
for k,ij in enumerate(planes):
    def ci(v):
        order=np.argsort(v)
        return np.interp([.05,.5,.95],np.cumsum(w[order]),v[order])
    print("plane",k,"theta mean/CI",np.rad2deg(w@theta[:,k]),np.rad2deg(ci(theta[:,k])),
          "gain mean/CI",w@np.exp(logs[:,k]),ci(np.exp(logs[:,k])),
          "beta mean",w@beta[:,ij])

EA=np.zeros((12,12)); EACAT=np.zeros((12,12))
Em=np.zeros(12); Emm=np.zeros((12,12))
EB=np.zeros((12,12)); EBbeta=np.zeros(12)
for st in range(0,N,10000):
    en=min(st+10000,N); L=en-st
    A=np.zeros((L,12,12)); B=np.zeros_like(A)
    for k,(i,j) in enumerate(planes):
        g=np.exp(logs[st:en,k]); co=np.cos(theta[st:en,k]); si=np.sin(theta[st:en,k])
        A[:,i,i]=g*co; A[:,i,j]=-g*si
        A[:,j,i]=g*si; A[:,j,j]=g*co
        B[:,i,i]=co/g; B[:,i,j]=si/g
        B[:,j,i]=-si/g; B[:,j,j]=co/g
    ww=w[st:en]
    targetmean=A@s["mu"]+beta[st:en]
    EA+=np.einsum("n,nij->ij",ww,A)
    EACAT+=np.einsum("n,nij->ij",ww,(A@C)@A.transpose(0,2,1))
    Em+=ww@targetmean
    Emm+=np.einsum("n,ni,nj->ij",ww,targetmean,targetmean)
    EB+=np.einsum("n,nij->ij",ww,B)
    EBbeta+=np.einsum("n,nij,nj->i",ww,B,beta[st:en])

Cy=EACAT+Emm-np.outer(Em,Em)
cross=s["P"]@C@EA.T
L=cross@np.linalg.inv(Cy)
R=np.eye(12)-L@cross.T
R=(R+R.T)/2
print("predictive sensor mean",Em)
print("remaining whitened reconstruction covariance eigenvalues",np.linalg.eigvalsh(R))
print("remaining whitened MSE",np.trace(R))
np.savez("/work/calibration_samples.npz",theta=theta,loggain=logs,beta=beta,weight=w,log_correction=logw)
np.savez("/work/calibration_moments.npz",EA=EA,EACAT=EACAT,mean=Em,cov=Cy,
         cross=cross,L=L,R=R,EB=EB,EBbeta=EBbeta)
