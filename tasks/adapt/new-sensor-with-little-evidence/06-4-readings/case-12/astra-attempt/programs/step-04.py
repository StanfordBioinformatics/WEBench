# WHY: Integrate a bounded sensor-parameter posterior using source and deployment means/covariances only.
import numpy as np
from scipy.special import ndtr, logsumexp
from numpy.polynomial.legendre import leggauss
s=np.load("/work/source.npz"); e=np.load("/work/evidence.npz"); d=np.load("/work/summaries.npz")
C=e["C"]; pairs=e["planes"].astype(int); mu=s["mu"]; m=d["mean"]; S=d["scatter"]; n=4
t,tw=leggauss(201); u,uw=leggauss(81); v,vw=leggauss(64)
theta=(4*np.pi/9)*t
lg=.4*u
T,U=np.meshgrid(theta,lg,indexing="ij")
T=T.ravel(); U=U.ravel()
qw=(tw[:,None]*uw[None,:]).ravel()
bx=1.5*v; bw=1.5*vw
c=np.cos(T); sn=np.sin(T); g=np.exp(U)
A=np.empty((len(T),2,2))
A[:,0,0]=g*c; A[:,0,1]=-g*sn; A[:,1,0]=g*sn; A[:,1,1]=g*c
B=np.transpose(A,(0,2,1))/g[:,None,None]**2
np.set_printoptions(precision=5,suppress=True)
for j,ij in enumerate(pairs):
    cp=C[np.ix_(ij,ij)]
    sp=S[np.ix_(ij,ij)]
    V=A@cp@np.transpose(A,(0,2,1))
    Q=np.linalg.inv(V)
    base=-2*(n-1)*U-.5*np.einsum("kij,ji->k",Q,sp)
    bc=m[ij]-np.einsum("kij,j->ki",A,mu[ij])
    sd1=np.sqrt(V[:,0,0]/n)
    k21=V[:,1,0]/V[:,0,0]
    sd2=np.sqrt((V[:,1,1]-V[:,1,0]**2/V[:,0,0])/n)
    cm=bc[:,1,None]+k21[:,None]*(bx[None,:]-bc[:,0,None])
    lo=(-1.5-cm)/sd2[:,None]; hi=(1.5-cm)/sd2[:,None]
    prob=np.where(lo>0,ndtr(-lo)-ndtr(-hi),ndtr(hi)-ndtr(lo))
    phi_lo=np.exp(-lo**2/2)/np.sqrt(2*np.pi)
    phi_hi=np.exp(-hi**2/2)/np.sqrt(2*np.pi)
    q1=np.exp(-.5*((bx[None,:]-bc[:,0,None])/sd1[:,None])**2)/(np.sqrt(2*np.pi)*sd1[:,None])*bw[None,:]
    mass=q1*prob
    Z=mass.sum(1)
    post=np.exp(base+np.log(np.maximum(Z,1e-300))+np.log(qw)-logsumexp(base+np.log(np.maximum(Z,1e-300))+np.log(qw)))
    eb=np.empty((len(T),2))
    eb[:,0]=(mass*bx[None,:]).sum(1)/Z
    raw1=cm*prob+sd2[:,None]*(phi_lo-phi_hi)
    raw2=(cm**2+sd2[:,None]**2)*prob+2*cm*sd2[:,None]*(phi_lo-phi_hi)+sd2[:,None]**2*(lo*phi_lo-hi*phi_hi)
    eb[:,1]=(q1*raw1).sum(1)/Z
    ebb=np.empty((len(T),2,2))
    ebb[:,0,0]=(mass*bx[None,:]**2).sum(1)/Z
    ebb[:,1,1]=(q1*raw2).sum(1)/Z
    ebb[:,0,1]=ebb[:,1,0]=(q1*raw1*bx[None,:]).sum(1)/Z
    tm=(post*T).sum(); ts=np.sqrt((post*(T-tm)**2).sum())
    um=(post*U).sum(); us=np.sqrt((post*(U-um)**2).sum())
    bm=post@eb
    bs=np.sqrt(np.einsum("k,kii->i",post,ebb)-bm**2)
    print("pair",j,"theta deg mean/sd",tm*180/np.pi,ts*180/np.pi,
          "loggain mean/sd",um,us,"beta mean",bm,"beta sd",bs,
          "P(theta>0)",post[T>0].sum())
    np.savez(f"/work/pair{j}.npz",theta=T,loggain=U,A=A,B=B,prob=post,
             beta_center=bc,V=V,beta1_nodes=bx,beta1_mass=mass/Z[:,None],
             beta_mean=eb,beta_second=ebb)
