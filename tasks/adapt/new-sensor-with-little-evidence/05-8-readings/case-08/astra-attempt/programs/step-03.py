# WHY: Integrate a statistical sensor-calibration model from supplied means/covariances and bounds.
# This estimates sensor parameters, without evaluating or fitting the classifier.
import numpy as np
from scipy.special import ndtr, ndtri, logsumexp
from numpy.polynomial.legendre import leggauss
D=np.load('/work/source_arrays.npz')
T=np.load('/work/sensor_stats.npz')
C=T['C']; S=T['S']; m=T['mean']; n=int(T['n']); planes=T['planes']
mu=D['mu']
nt,ng,nq=181,101,96
xt,wt=leggauss(nt); xg,wg=leggauss(ng); xq,wq=leggauss(nq)
theta=xt*(4*np.pi/9); logs=xg*.4
tt,ll=np.meshgrid(theta,logs,indexing='ij')
th=tt.ravel(); lg=ll.ravel(); gain=np.exp(lg)
gw=(wt[:,None]*wg[None,:]).ravel()
cs=np.cos(th); sn=np.sin(th)
R=np.empty((len(th),2,2))
R[:,0,0]=R[:,1,1]=cs
R[:,1,0]=sn; R[:,0,1]=-sn
A=R*gain[:,None,None]
out={}
np.set_printoptions(precision=5,suppress=True)
for b,ij in enumerate(planes):
    Cb=C[np.ix_(ij,ij)]; Hb=np.linalg.inv(Cb)
    Qb=(n-1)*S[np.ix_(ij,ij)]
    K=np.einsum('nij,jk,nlk->nil',R,Hb,R)/(gain[:,None,None]**2)
    tr=np.einsum('nij,ji->n',K,Qb)
    V=np.einsum('nij,jk,nlk->nil',A,Cb,A)/n
    center=m[ij]-np.einsum('nij,j->ni',A,mu[ij])
    sd=np.sqrt(np.diagonal(V,axis1=1,axis2=2))
    rho=V[:,0,1]/(sd[:,0]*sd[:,1])
    lo=(-1.5-center)/sd; hi=(1.5-center)/sd
    qlo=ndtr(lo[:,0]); qhi=ndtr(hi[:,0])
    q=qlo[:,None]+(qhi-qlo)[:,None]*(xq[None,:]+1)/2
    z0=ndtri(np.clip(q,1e-15,1-1e-15))
    sv=np.sqrt(1-rho**2)
    cond=ndtr((hi[:,1,None]-rho[:,None]*z0)/sv[:,None])-ndtr((lo[:,1,None]-rho[:,None]*z0)/sv[:,None])
    prob=(qhi-qlo)*(cond@(wq/2))
    logpost=-2*(n-1)*lg-.5*tr+np.log(np.maximum(prob,1e-300))+np.log(gw)
    p=np.exp(logpost-logsumexp(logpost))
    pth=p.reshape(nt,ng).sum(axis=1)
    pg=p.reshape(nt,ng).sum(axis=0)
    tq=np.interp([.05,.5,.95],np.cumsum(pth),theta)
    gq=np.exp(np.interp([.05,.5,.95],np.cumsum(pg),logs))
    print("pair",b,ij,"angle mean/deviation deg",
          np.degrees(p@th),np.degrees(np.sqrt(p@th**2-(p@th)**2)),
          "angle 5/50/95%",np.degrees(tq),
          "gain mean",p@gain,"gain 5/50/95%",gq)
    print(" boundary angle masses",p[th<np.radians(-60)].sum(),p[th>np.radians(60)].sum(),
          "mean offset-box probability",p@prob)
    out[f'p{b}']=p
    out[f'center{b}']=center
    out[f'V{b}']=V
out.update(theta=th,loggain=lg,A=A,theta_axis=theta,loggain_axis=logs)
np.savez('/work/pair_posteriors.npz',**out)
