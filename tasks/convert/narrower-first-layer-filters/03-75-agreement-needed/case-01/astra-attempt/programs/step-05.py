# WHY: Construct weights-only kernel-product metrics and norm-preserving 3x3 projections.
import numpy as np
from scipy.linalg import solve, block_diag
D=np.load("/work/source_weights.npz")
w=D["conv1_w"]; v=D["conv2_w"]
alpha,blur,rho=3.25,.15,.95
N=256
fy=np.fft.fftfreq(N)[:,None]; fx=np.fft.fftfreq(N)[None,:]
r2=fx*fx+fy*fy
spec=(r2+(1/64)**2)**(-alpha/2)*np.exp(-4*np.pi*np.pi*blur**2*r2)
cov=np.fft.ifft2(spec).real; cov/=cov[0,0]
small=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
large=np.array([(y,x) for y in range(-5,6) for x in range(-4,5)])
def metric(p):
    d=p[:,None]-p[None,:]
    return cov[d[:,:,0]%N,d[:,:,1]%N]
S=metric(small); K=metric(large)
keep=np.flatnonzero(np.abs(small[:,1])<=1)
ix=(np.arange(32)[:,None]*15+keep).ravel()
idx=np.arange(480).reshape(32,15)
V2=np.sum(v*v,axis=0)
Qfull=np.zeros((480,480))
Qdiag_blocks=np.zeros((32,15,15))
for i,ni in [(0,1),(1,1),(2,13),(15,1)]:
    for j,nj in [(0,1),(1,14),(15,1)]:
        L=np.zeros((64,99,480))
        factor=ni*nj/256
        for a in range(-2,3):
            for b in range(-1,2):
                if not (0<=2*i+a<32 and 0<=2*j+b<32):
                    continue
                pp=small+np.array([2*a,2*b])
                absolute=pp+np.array([4*i,4*j])
                mask=np.all((absolute>=0)&(absolute<64),axis=1)
                P=(pp[:,0]+5)*9+pp[:,1]+4
                for t in np.flatnonzero(mask):
                    L[:,P[t],idx[:,t]]+=v[:,:,a+2,b+1]
                Sm=S*mask[:,None]*mask[None,:]
                Qdiag_blocks+=factor*V2[:,a+2,b+1,None,None]*Sm[None,:,:]
        KL=np.matmul(K,L)
        Qfull+=factor*(L.reshape(-1,480).T@KL.reshape(-1,480))
Qdiag=block_diag(*Qdiag_blocks)
Qfull=(Qfull+Qfull.T)/2
Qdiag=(Qdiag+Qdiag.T)/2
B=w.transpose(0,2,3,1).reshape(480,3)
T=np.zeros((32,288))
for o in range(32):
    T[o,o*9:(o+1)*9]=1
dc=w.sum(axis=(2,3))
S9=S[np.ix_(keep,keep)]
h=solve(S9,np.ones(9),assume_a="pos"); h/=h.sum()
C=np.full((3,3),rho); np.fill_diagonal(C,1.)
oldnorm=np.einsum("ocp,cd,pq,odq->o",w.reshape(32,3,15),C,S,w.reshape(32,3,15))
center=dc[:,:,None]*h
centernorm=np.einsum("ocp,cd,pq,odq->o",center,C,S9,center)
print("Minimum feasible norm margin:", np.min(oldnorm-centernorm))
def renorm(x):
    x=x.reshape(32,9,3).transpose(0,2,1)
    u=x-center
    en=np.einsum("ocp,cd,pq,odq->o",u,C,S9,u)
    gain=np.sqrt(np.maximum(oldnorm-centernorm,0)/en)
    return center+gain[:,None,None]*u,gain
def err(x,Q):
    E=-B.copy(); E[ix]+=x.reshape(32,3,9).transpose(0,2,1).reshape(288,3)
    return np.einsum("pc,pq,cd,qd->",E,Q,C,E)
source_d=np.einsum("pc,pq,cd,qd->",B,Qdiag,C,B)
source_f=np.einsum("pc,pq,cd,qd->",B,Qfull,C,B)
print("source coefficient metric energies direct/composed:",source_d,source_f)
outputs={}
for lam in [0.,.25,.5,1.]:
    Q=(1-lam)*Qdiag+lam*Qfull
    A=Q[np.ix_(ix,ix)]
    R=Q[np.ix_(ix,np.arange(480))]@B
    X=solve(A,R,assume_a="pos")
    Z=solve(A,T.T,assume_a="pos")
    X+=Z@solve(T@Z,dc-T@X,assume_a="pos")
    x,gain=renorm(X)
    un=X.reshape(32,9,3).transpose(0,2,1)
    print("lambda",lam,
          "unnormalized relative errors",round(err(un,Qdiag)/source_d,5),round(err(un,Qfull)/source_f,5),
          "normalized relative errors",round(err(x,Qdiag)/source_d,5),round(err(x,Qfull)/source_f,5))
    print("norm correction",np.round(gain,3))
    print("DC error",np.max(np.abs(x.sum(axis=2)-dc)),"max weight",np.max(np.abs(x)))
    outputs[str(lam)]=x
    np.savez("/work/projection_"+str(lam)+".npz",
             conv1_w=x.reshape(32,3,3,3).astype(np.float64),
             conv1_b=D["conv1_b"].astype(np.float64))
for lam in [.25,.5,1.]:
    print("Relative Frobenius displacement vs direct, lambda",lam,
          np.linalg.norm(outputs[str(lam)]-outputs["0.0"])/np.linalg.norm(outputs["0.0"]))
np.savez("/work/coefficient_metrics.npz",S=S,C=C,Qdiag=Qdiag,Qfull=Qfull,keep=keep,
         alpha=alpha,blur=blur,rho=rho,h=h,oldnorm=oldnorm,centernorm=centernorm)
