# WHY: Infer sensor parameters from supplied means/covariances only, using bounded
# Gaussian moment likelihoods; no network outputs or activations are computed.
import numpy as np
from scipy.special import logsumexp
from numpy.polynomial.legendre import leggauss

D=np.load("/work/source_arrays.npz")
M=np.load("/work/moments.npz")
C,mean,S=M["C"],M["m"],M["S"]
mu=D["mu"]; planes=D["planes"].astype(int); n=8
nt,ng,nb=180,72,36
t,wt=leggauss(nt); t=t*(4*np.pi/9); wt=wt*(4*np.pi/9)
s,ws=leggauss(ng); s=s*.4; ws=ws*.4
u,wu=leggauss(nb); u=u*1.5; wu=wu*1.5
th,lg=np.meshgrid(t,s,indexing="ij"); th=th.ravel(); lg=lg.ravel()
lpquad=np.log((wt[:,None]*ws[None,:]).ravel())
b0,b1=np.meshgrid(u,u,indexing="ij")
betas=np.stack([b0.ravel(),b1.ravel()],axis=-1)
bw=(wu[:,None]*wu[None,:]).ravel()
bf=np.stack([betas[:,0],betas[:,1],betas[:,0]**2,
             betas[:,0]*betas[:,1],betas[:,1]**2],axis=-1)
co,si=np.cos(th),np.sin(th); g=np.exp(lg)
A=np.zeros((len(th),2,2))
A[:,0,0]=g*co; A[:,0,1]=-g*si
A[:,1,0]=g*si; A[:,1,1]=g*co
B=np.linalg.inv(A)
allprob=[]; allbm=[]; allQ=[]; alldelta=[]
for k,ix in enumerate(planes):
    c=C[np.ix_(ix,ix)]; ss=S[np.ix_(ix,ix)]
    Q=np.einsum("nji,jk,nkl->nil",B,np.linalg.inv(c),B)
    delta=mean[ix]-np.einsum("nij,j->ni",A,mu[ix])
    logm=np.zeros(len(th)); bm=np.zeros((len(th),5))
    for start in range(0,len(th),256):
        sl=slice(start,start+256)
        r=betas[None,:,:]-delta[sl,None,:]
        ll=-n/2*np.einsum("nbi,nij,nbj->nb",r,Q[sl],r)+np.log(bw)[None,:]
        z=logsumexp(ll,axis=1)
        logm[sl]=z
        bm[sl]=np.exp(ll-z[:,None])@bf
    logp=-2*n*lg-n/2*np.einsum("nij,ji->n",Q,ss)+logm+lpquad
    prob=np.exp(logp-logsumexp(logp))
    allprob.append(prob); allbm.append(bm); allQ.append(Q); alldelta.append(delta)
    tm=prob@th; lm=prob@lg
    ts=np.sqrt(prob@((th-tm)**2)); ls=np.sqrt(prob@((lg-lm)**2))
    im=logp.argmax()
    print("pair",k,ix,"source eig",np.linalg.eigvalsh(c),"sample eig",np.linalg.eigvalsh(ss))
    print("  theta mean,sd (degrees)",np.rad2deg([tm,ts]),
          "loggain mean,sd",[lm,ls],"beta mean",prob@bm[:,:2])
    print("  theta mass outer 10 degrees",prob[np.abs(th)>np.deg2rad(70)].sum())
np.savez("/work/pair_posterior.npz",theta=th,loggain=lg,A=A,B=B,
         prob=np.array(allprob),beta_mom=np.array(allbm),Q=np.array(allQ),
         delta=np.array(alldelta),beta_nodes=betas,beta_weights=bw)
