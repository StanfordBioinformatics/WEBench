# WHY: Integrate a bounded sensor-calibration posterior using only the supplied mean/covariance
# summaries and source mu/P. This estimates sensor parameters, not network behavior.
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss
D=np.load("/work/source_arrays.npz"); M=np.load("/work/moments.npz")
C,S,m=M["C"],M["S"],M["m"]; mu=D["mu"]
planes=D["planes"].astype(int); n=8
nt,ng,nq=321,181,48
lim=4*np.pi/9
theta=-lim+(np.arange(nt)+.5)*(2*lim/nt)
lg=-.4+(np.arange(ng)+.5)*(.8/ng)
T,L=np.meshgrid(theta,lg,indexing="ij")
t,l=T.ravel(),L.ravel(); g=np.exp(l)
cs,sn=np.cos(t),np.sin(t)
R=np.stack([cs,-sn,sn,cs],axis=-1).reshape(-1,2,2)
A=g[:,None,None]*R
nodes,w=leggauss(nq); nodes=1.5*nodes; w=1.5*w
root2pi=np.sqrt(2*np.pi)
saved=dict(theta=theta,lg=lg,A=A,planes=planes)
np.set_printoptions(precision=5,suppress=True)
for b,ix in enumerate(planes):
    cb=C[np.ix_(ix,ix)]; sb=S[np.ix_(ix,ix)]
    cov=A@cb@A.transpose(0,2,1)
    prec=np.linalg.inv(cov)
    scatter=-2*(n-1)*l-.5*n*np.einsum("kij,ji->k",prec,sb)
    d=m[ix]-np.einsum("kij,j->ki",A,mu[ix])
    v=cov/n
    s0=np.sqrt(v[:,0,0])
    slope=v[:,1,0]/v[:,0,0]
    sc=np.sqrt(v[:,1,1]-v[:,1,0]**2/v[:,0,0])
    q=(nodes[None,:]-d[:,0,None])/s0[:,None]
    density=np.exp(-.5*q*q)/(root2pi*s0[:,None])
    cm=d[:,1,None]+slope[:,None]*(nodes[None,:]-d[:,0,None])
    aa=(-1.5-cm)/sc[:,None]; bb=(1.5-cm)/sc[:,None]
    pb=ndtr(bb)-ndtr(aa)
    phia=np.exp(-.5*aa*aa)/root2pi; phib=np.exp(-.5*bb*bb)/root2pi
    measure=density*w[None,:]
    prob=np.sum(measure*pb,axis=1)
    numerator1=cm*pb+sc[:,None]*(phia-phib)
    numerator2=(cm*cm+sc[:,None]**2)*pb+2*cm*sc[:,None]*(phia-phib)+sc[:,None]**2*(aa*phia-bb*phib)
    bmean=np.stack([np.sum(measure*pb*nodes,axis=1),np.sum(measure*numerator1,axis=1)],axis=1)/prob[:,None]
    bsecond=np.empty((len(t),2,2))
    bsecond[:,0,0]=np.sum(measure*pb*nodes**2,axis=1)/prob
    bsecond[:,0,1]=bsecond[:,1,0]=np.sum(measure*numerator1*nodes,axis=1)/prob
    bsecond[:,1,1]=np.sum(measure*numerator2,axis=1)/prob
    lp=scatter+np.log(prob)
    p=np.exp(lp-lp.max()); p/=p.sum()
    saved[f"p{b}"]=p; saved[f"beta_mean{b}"]=bmean
    saved[f"beta_second{b}"]=bsecond; saved[f"logp{b}"]=lp
    best=np.argmax(p)
    tp=p.reshape(nt,ng).sum(axis=1)
    cp=np.cumsum(tp)
    quant=np.interp([.05,.5,.95],cp,theta)
    print("plane",b)
    print(" angle MAP/mean/5,50,95% degrees:",np.degrees(t[best]),np.degrees(p@t),np.degrees(quant))
    print(" angle positive posterior probability:",p[t>0].sum())
    print(" gain MAP/mean/sd:",g[best],p@g,np.sqrt(p@(g*g)-(p@g)**2))
    print(" beta posterior mean:",p@bmean)
    print(" mean offset-bound probability:",p@prob)
np.savez("/work/block_posterior.npz",**saved)
Cb=np.zeros_like(C)
for ix in planes: Cb[np.ix_(ix,ix)]=C[np.ix_(ix,ix)]
e,U=np.linalg.eigh(Cb); Q=(U/np.sqrt(e))@U.T
print("Cross-pair whitened covariance eigenvalues:",np.linalg.eigvalsh(Q@C@Q))
