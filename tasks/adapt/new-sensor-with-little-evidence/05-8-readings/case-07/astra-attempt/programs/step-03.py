# WHY: Integrate a statistical sensor-calibration model using only source and deployment means/covariances, never network behavior.
import numpy as np
from scipy.special import ndtr, logsumexp
from numpy.polynomial.legendre import leggauss
D=np.load("/work/inputs.npz"); M=np.load("/work/moments.npz")
C=M["C"]; S=M["S"]; m=M["m"]; mu=D["mu"]
pairs=D["planes"].astype(int); n=8
nt,ng,nb=160,80,80
xt,wt=leggauss(nt); xg,wg=leggauss(ng); xb,wb=leggauss(nb)
theta=xt*(4*np.pi/9); lg=xg*.4
TT,LL=np.meshgrid(theta,lg,indexing="ij")
tv=TT.ravel(); lv=LL.ravel()
qw=(wt[:,None]*wg[None,:]).ravel()
cs=np.cos(tv); sn=np.sin(tv); g=np.exp(lv)
R=np.stack([cs,-sn,sn,cs],axis=1).reshape(-1,2,2)
AA=g[:,None,None]*R
bx=1.5*xb; bw=1.5*wb
out=dict(theta=tv,loggain=lv,A=AA,gridweight=qw)
np.set_printoptions(precision=5,suppress=True)
Cblock=np.zeros_like(C)
for b,ij in enumerate(pairs):
    c=C[np.ix_(ij,ij)]; s=S[np.ix_(ij,ij)]
    Cblock[np.ix_(ij,ij)]=c
    V=np.einsum("nai,ij,nbj->nab",AA,c,AA)
    Vinv=np.linalg.inv(V)
    base=-2*(n-1)*lv-(n/2)*np.einsum("nij,ji->n",Vinv,s)
    a=m[ij]-np.einsum("nij,j->ni",AA,mu[ij])
    sx=np.sqrt(V[:,0,0]/n)
    slope=V[:,1,0]/V[:,0,0]
    sy=np.sqrt((V[:,1,1]-V[:,1,0]**2/V[:,0,0])/n)
    u=(bx[None,:]-a[:,0,None])/sx[:,None]
    den=np.exp(-u*u/2)/(np.sqrt(2*np.pi)*sx[:,None])
    cy=a[:,1,None]+slope[:,None]*(bx[None,:]-a[:,0,None])
    lo=(-1.5-cy)/sy[:,None]; hi=(1.5-cy)/sy[:,None]
    prob=np.where(lo>0,ndtr(-lo)-ndtr(-hi),ndtr(hi)-ndtr(lo))
    plo=np.exp(-lo*lo/2)/np.sqrt(2*np.pi)
    phi=np.exp(-hi*hi/2)/np.sqrt(2*np.pi)
    ey=cy*prob+sy[:,None]*(plo-phi)
    eyy=(cy*cy+sy[:,None]**2)*prob+2*cy*sy[:,None]*(plo-phi)+sy[:,None]**2*(lo*plo-hi*phi)
    w=den*bw[None,:]
    Q=np.sum(w*prob,axis=1)
    qsafe=np.maximum(Q,1e-300)
    e1=np.sum(w*prob*bx[None,:],axis=1)/qsafe
    e2=np.sum(w*ey,axis=1)/qsafe
    e11=np.sum(w*prob*bx[None,:]**2,axis=1)/qsafe
    e12=np.sum(w*ey*bx[None,:],axis=1)/qsafe
    e22=np.sum(w*eyy,axis=1)/qsafe
    eBeta=np.stack([e1,e2],axis=1)
    eb2=np.stack([e11,e12,e12,e22],axis=1).reshape(-1,2,2)
    lw=base+np.log(qsafe)+np.log(qw)
    p=np.exp(lw-logsumexp(lw))
    Et=np.sum(p*tv); Eg=np.sum(p*np.exp(lv))
    print("pair",b,"angle mean/sd",Et,np.sqrt(np.sum(p*(tv-Et)**2)),
          "gain mean/sd",Eg,np.sqrt(np.sum(p*(np.exp(lv)-Eg)**2)))
    bmean=np.sum(p[:,None]*eBeta,axis=0)
    bcov=np.sum(p[:,None,None]*eb2,axis=0)-np.outer(bmean,bmean)
    print(" beta mean",bmean,"sd",np.sqrt(np.diag(bcov)))
    loc=np.einsum("nij,j->ni",AA,mu[ij])+eBeta
    print(" posterior sensor mean",np.sum(p[:,None]*loc,axis=0),
          "mean box probability",np.sum(p*Q))
    # Report angular posterior quantiles, including possible alternate modes.
    pth=p.reshape(nt,ng).sum(1)
    print(" angle q05,q50,q95",np.interp([.05,.5,.95],np.cumsum(pth),theta))
    out[f"p{b}"]=p
    out[f"Q{b}"]=Q
    out[f"betamean{b}"]=eBeta
    out[f"beta2{b}"]=eb2
np.savez("/work/pair_posterior.npz",**out)
np.save("/work/Cblock.npy",Cblock)
eb,ub=np.linalg.eigh(Cblock)
wh=ub@np.diag(eb**-.5)@ub.T
print("Full covariance relative to block model eigenvalues",np.linalg.eigvalsh(wh@C@wh))
