# WHY: Construct covariance and overlapping-convolution weight operators from weights and BN summary statistics.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq, lsq_linear
from scipy.special import ndtr
S=np.load('/work/source_weights.npz')
G=np.load('/work/geometry_initial.npz')
A=G['A'].reshape(128,128,7)
gam,beta,b,R,Vh,q=[G[k] for k in ['gam','beta','b','R','Vh','q']]
offset=np.arange(-3,4)
valid=np.array([[0<=p+t<8 for t in offset] for p in range(8)],float)
pvalid=valid.mean(0)
P=valid.T@valid/8
Bmean=np.einsum('ict,t->ic',A,pvalid)
g5=S['bn5_gamma'].astype(float); t5=S['bn5_beta']/g5
phi5=np.exp(-t5*t5/2)/np.sqrt(2*np.pi)
mean5=g5*(phi5+t5*ndtr(t5))
# Recover a stationary mean summary, regularized toward the preceding BN summary.
ridge=.5
sol=lsq_linear(np.vstack((Bmean,np.sqrt(ridge)*np.eye(128))),
               np.r_[beta-b,np.sqrt(ridge)*mean5],bounds=(0,np.inf),tol=1e-12)
mu=sol.x
mean_shift=np.einsum('ict,pt,c->ip',A,valid-pvalid,mu)
between=np.mean(mean_shift**2,axis=1)
desired=gam**2-between
print("BN mean-summary residual RMS",np.sqrt(np.mean((Bmean@mu-(beta-b))**2)))
print("inferred channel means",np.percentile(mu,[0,10,50,90,100]))
print("padding mean-variance fraction",np.percentile(between/gam**2,[0,25,50,75,100]))
assert np.all(desired>0)
Ch=np.load('/work/channel_prior.npy')
ec,U=eigh(Ch); Chs=(U*np.sqrt(ec))@U.T
X=np.einsum('ict,cd->idt',A,Chs)
def variances(rho):
    B=P*rho**np.abs(offset[:,None]-offset[None,:])
    return np.einsum('ict,ts,ics->i',X,B,X)
rho=brentq(lambda r:np.mean(np.log(variances(r)/desired)),0,.98)
B=P*rho**np.abs(offset[:,None]-offset[None,:])
D=np.einsum('ict,ts,ids->icd',X,B,X)
tr=np.trace(D,axis1=1,axis2=2)
Dn=D/tr[:,None,None]
Gram=np.einsum('icd,jcd->ij',Dn,Dn)
rhs=desired/tr-1
alpha=np.linalg.solve(Gram,rhs)
Ccorr=np.eye(128)+np.einsum('i,icd->cd',alpha,Dn)
ev,U=eigh(Ccorr)
print("inferred vertical correlation",rho)
print("channel covariance correction eigen range",ev[[0,-1]])
# Retain positive definiteness if the exact moment equations require too large an adjustment.
regularization=0.0
while ev.min()<.05:
    regularization=.001 if regularization==0 else regularization*2
    alpha=np.linalg.solve(Gram+regularization*np.eye(128),rhs)
    Ccorr=np.eye(128)+np.einsum('i,icd->cd',alpha,Dn)
    ev,U=eigh(Ccorr)
Cfinal=Chs@Ccorr@Chs
print("variance-equation regularization",regularization)
actual=np.einsum('icd,cd->i',D,Ccorr)+between
print("BN total variance relative residual",np.linalg.norm(actual-gam**2)/np.linalg.norm(gam**2))
ec,U=eigh(Cfinal); Cfs=(U*np.sqrt(ec))@U.T
# Basis of original physical convolutional filters, with average within-position variance metric.
Basis=Vh.reshape(128,128,7)
Xbasis=np.einsum('ict,cd->idt',Basis,Cfs)
CoordCov=np.einsum('ict,ts,jcs->ij',Xbasis,B,Xbasis)
ev,U=eigh(CoordCov)
Cs=(U*np.sqrt(ev))@U.T; Ci=(U/np.sqrt(ev))@U.T
# Account for the known padding-mean component as an additional covariance term.
shifts_basis=np.einsum('ict,pt,c->ip',Basis,valid-pvalid,mu)
TotalCov=CoordCov+shifts_basis@shifts_basis.T/8
ev,U=eigh(TotalCov)
Cs=(U*np.sqrt(ev))@U.T;Ci=(U/np.sqrt(ev))@U.T
N=R@Cs/gam[:,None]
print("source normalized norm range",np.linalg.norm(N,axis=1)[[np.argmin(np.linalg.norm(N,axis=1)),np.argmax(np.linalg.norm(N,axis=1))]])
physical_basis=(Ci@Vh).reshape(128,128,7)
T8=rho**np.abs(np.arange(8)[:,None]-np.arange(8)[None,:])
et,U=eigh(T8); Ts=(U*np.sqrt(et))@U.T
M=[]
for p in range(8):
    op=np.zeros((128,128,8))
    for j,t in enumerate(offset):
        if 0<=p+t<8: op[:,:,p+t]=physical_basis[:,:,j]
    whitened=np.einsum('ict,cd,ts->ids',op,Cfs,Ts).reshape(128,-1)
    M.append(whitened)
M=np.array(M)
# Treat the padding-mean direction as one further deterministic weight coordinate
# in this weight-space metric, so the average direction norm remains normalized.
pad_basis=Ci@shifts_basis
M=np.concatenate((M,pad_basis.T[:,:,None]),axis=2)
Rpq=np.einsum('pid,qjd->pqij',M,M)
print("average position-Gram deviation",np.linalg.norm(np.mean(Rpq[np.arange(8),np.arange(8)],axis=0)-np.eye(128)))
np.savez('/work/pooled_geometry.npz',N=N,Rpq=Rpq,Ci=Ci,Vh=Vh,q=q,gam=gam,beta=beta,
         mu=mu,rho=rho,valid=valid,pvalid=pvalid,Cfinal=Cfinal,
         mean_shift=mean_shift,pad_basis=pad_basis)
