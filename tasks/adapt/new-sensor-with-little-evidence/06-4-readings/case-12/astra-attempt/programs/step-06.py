# WHY: Compute posterior sensor moments and an analytic affine calibration; verify Monte Carlo stability without network execution.
import sys, numpy as np
sys.path.insert(0,"/work")
from posterior import draw
s=np.load("/work/source.npz"); e=np.load("/work/evidence.npz")
p=np.load("/work/posterior_samples.npz")
T2,U2,b2,lw2=draw(300000,117032)
T=np.concatenate([p["theta"],T2]); U=np.concatenate([p["loggain"],U2])
beta=np.concatenate([p["beta"],b2]); lw=np.concatenate([p["logweight"],lw2])
np.savez("/work/posterior_samples.npz",theta=T,loggain=U,beta=beta,logweight=lw)
pairs=e["planes"].astype(int); order=pairs.ravel(); back=np.argsort(order)
C=e["C"][np.ix_(order,order)]; mu=s["mu"][order].reshape(6,2)
A=np.empty((len(T),6,2,2))
g=np.exp(U); co=g*np.cos(T); si=g*np.sin(T)
A[:,:,0,0]=co; A[:,:,0,1]=-si; A[:,:,1,0]=si; A[:,:,1,1]=co
def moments(sl):
    a=A[sl]; be=beta[sl]; l=lw[sl]
    w=np.exp(l-l.max()); w/=w.sum()
    ea=np.zeros((12,12)); ev=np.zeros((12,12))
    for j in range(6):
        ea[2*j:2*j+2,2*j:2*j+2]=np.einsum("n,nij->ij",w,a[:,j])
        for k in range(j,6):
            v=np.einsum("nij,jk,nlk->nil",a[:,j],C[2*j:2*j+2,2*k:2*k+2],a[:,k],optimize=True)
            block=np.einsum("n,nij->ij",w,v)
            ev[2*j:2*j+2,2*k:2*k+2]=block
            ev[2*k:2*k+2,2*j:2*j+2]=block.T
    center=(np.einsum("nbij,bj->nbi",a,mu)+be).reshape(-1,12)
    em=w@center
    dc=center-em
    vc=dc.T@(w[:,None]*dc)
    return ea[np.ix_(back,back)],em[back],(ev+vc)[np.ix_(back,back)],vc[np.ix_(back,back)]
r1=moments(slice(0,300000)); r2=moments(slice(300000,None)); ea,em,cv,vc=moments(slice(None))
P=s["P"]; C0=e["C"]
cross=P@C0@ea.T
L=np.linalg.solve(cv,cross.T).T
Q=np.eye(12)-L@cross.T
Q=(Q+Q.T)/2
L1=np.linalg.solve(r1[2],(P@C0@r1[0].T).T).T
L2=np.linalg.solve(r2[2],(P@C0@r2[0].T).T).T
np.set_printoptions(precision=6,suppress=True)
print("independent-batch max mean difference",np.max(np.abs(r1[1]-r2[1])))
print("independent-batch max calibration difference",np.max(np.abs(L1-L2)))
print("sensor predictive mean",em)
print("sensor mean posterior SD",np.sqrt(np.diag(vc)))
print("latent residual covariance eigenvalues",np.linalg.eigvalsh(Q))
print("latent residual trace",np.trace(Q))
print("first-layer linear preactivation residual variances",np.diag(s["W1"]@Q@s["W1"].T))
print("posterior angle quantiles, degrees")
w=np.exp(lw-lw.max()); w/=w.sum()
for j in range(6):
    ix=np.argsort(T[:,j]); cw=np.cumsum(w[ix])
    print(j,np.interp([.025,.25,.5,.75,.975],cw,T[ix,j])*180/np.pi)
np.savez("/work/calibration_moments.npz",mean_A=ea,mean_new=em,cov_new=cv,
         covariance_sensor_mean=vc,calibration=L,residual_covariance=Q)
answer={k:s[k].copy() for k in s.files}
answer["mu"]=em.astype(np.float64)
answer["P"]=L.astype(np.float64)
np.savez("/work/answer.npz",**answer)
print("Wrote /work/answer.npz; classifier layers unchanged.")
