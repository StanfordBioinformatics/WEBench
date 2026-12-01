# WHY: Numerically integrate the bounded sensor parameters using Gaussian
# sufficient-statistic likelihoods. No classifier outputs or activations are used.
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss

F=np.load("/work/source_arrays.npz")
T=np.load("/work/summaries.npz")
C,S,m=T["C"],T["S"],T["m"]
mu=F["mu"]; planes=F["planes"].astype(int)
n=8
tt,tw=leggauss(192); ll,lw=leggauss(96)
tt=tt*(4*np.pi/9); tw=tw*(4*np.pi/9)
ll=ll*.4; lw=lw*.4
theta,ell=np.meshgrid(tt,ll,indexing="ij")
theta=theta.ravel(); ell=ell.ravel()
qw=np.outer(tw,lw).ravel()
ct,st=np.cos(theta),np.sin(theta)
R=np.stack([ct,-st,st,ct],axis=1).reshape(-1,2,2)
A=np.exp(ell)[:,None,None]*R
Ai=np.exp(-ell)[:,None,None]*R.transpose(0,2,1)
bx,bw=leggauss(64); bx=1.5*bx; bw=1.5*bw
out={"theta":theta,"ell":ell,"qw":qw,"A":A,"Ai":Ai}
normconst=np.sqrt(2*np.pi)

for b,idx in enumerate(planes):
    cb=C[np.ix_(idx,idx)]; sb=S[np.ix_(idx,idx)]
    V=A@cb@A.transpose(0,2,1)
    Vinv=Ai.transpose(0,2,1)@np.linalg.inv(cb)@Ai
    trace=np.einsum("nij,ji->n",Vinv,sb)
    delta=m[idx]-np.einsum("nij,j->ni",A,mu[idx])
    H=V/n
    s1=np.sqrt(H[:,0,0])
    coef=H[:,1,0]/H[:,0,0]
    sc=np.sqrt(H[:,1,1]-H[:,1,0]**2/H[:,0,0])
    z1=(bx[None,:]-delta[:,0,None])/s1[:,None]
    w1=bw[None,:]*np.exp(-z1*z1/2)/(normconst*s1[:,None])
    mc=delta[:,1,None]+coef[:,None]*(bx[None,:]-delta[:,0,None])
    lo=(-1.5-mc)/sc[:,None]; hi=(1.5-mc)/sc[:,None]
    Z2=ndtr(hi)-ndtr(lo)
    plo=np.exp(-lo*lo/2)/normconst
    phi=np.exp(-hi*hi/2)/normconst
    diff=plo-phi
    raw2=mc*Z2+sc[:,None]*diff
    raw22=(mc*mc+sc[:,None]**2)*Z2+2*mc*sc[:,None]*diff+sc[:,None]**2*(lo*plo-hi*phi)
    Z=(w1*Z2).sum(axis=1)
    eb=np.stack([(w1*Z2*bx).sum(axis=1),(w1*raw2).sum(axis=1)],axis=1)/Z[:,None]
    ebb=np.empty((len(theta),2,2))
    ebb[:,0,0]=(w1*Z2*bx**2).sum(axis=1)/Z
    ebb[:,0,1]=ebb[:,1,0]=(w1*raw2*bx).sum(axis=1)/Z
    ebb[:,1,1]=(w1*raw22).sum(axis=1)/Z
    logp=-2*(n-1)*ell-.5*n*trace+np.log(Z)+np.log(qw)
    prob=np.exp(logp-logp.max()); prob/=prob.sum()
    for name,value in [("prob",prob),("delta",delta),("H",H),
                       ("beta_mean",eb),("beta_second",ebb)]:
        out[f"{name}{b}"]=value
    meanang=prob@theta
    sdang=np.sqrt(prob@(theta-meanang)**2)
    meanell=prob@ell
    sdell=np.sqrt(prob@(ell-meanell)**2)
    ebet=prob@eb
    sdbet=np.sqrt(np.einsum("n,nii->i",prob,ebb)-ebet**2)
    marginaltheta=prob.reshape(len(tt),len(ll)).sum(axis=1)
    # Report a density mode (rather than a quadrature-mass mode).
    imax=np.argmax(logp-np.log(qw))
    print("pair",b,idx,
          "\n angle mean/sd (deg)",np.rad2deg([meanang,sdang]),
          "P(angle>0)",prob[theta>0].sum(),
          "\n loggain mean/sd",meanell,sdell,
          "\n beta mean/sd",ebet,sdbet,
          "\n marginal sensor density mode (angle deg, loggain)",
          np.rad2deg(theta[imax]),ell[imax])
np.savez("/work/calibration_quadrature.npz",**out)
