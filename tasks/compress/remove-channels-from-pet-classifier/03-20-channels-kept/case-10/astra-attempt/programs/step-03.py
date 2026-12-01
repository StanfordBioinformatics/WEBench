# WHY: Build weight-only similarity metrics and BN-derived scaling for a joint tensor decomposition.
import numpy as np
from scipy.special import ndtr
d=np.load("/work/folded.npz")
K,b,F,f=[d[k] for k in ["K","b","F","f"]]
gamma=np.asarray(W["bn6_gamma"]);beta=np.asarray(W["bn6_beta"])
g5=np.asarray(W["bn5_gamma"]);t5=np.asarray(W["bn5_beta"])/g5
p5=ndtr(t5);ph5=np.exp(-.5*t5*t5)/np.sqrt(2*np.pi)
mu5=g5*(ph5+t5*p5)
v5=g5*g5*((1+t5*t5)*p5+t5*ph5-(ph5+t5*p5)**2)
Z5=np.asarray(W["conv5_w"]).reshape(128,-1)
Z5=Z5/np.linalg.norm(Z5,axis=1)[:,None]
G5=np.clip(Z5@Z5.T,-1,1)
cs=[p5, ph5/np.sqrt(2), -t5*ph5/np.sqrt(6), (t5*t5-1)*ph5/np.sqrt(24)]
P5=sum((g5*c)[:,None]*(g5*c)[None,:]*G5**m for m,c in enumerate(cs,1))
P5+=np.diag(v5-np.diag(P5))
n=np.linalg.norm(K,axis=1)
Craw=K@K.T/(n[:,None]*n[None,:])
K3=K.reshape(128,128,7)
Cv=[]
for rho in [0.0,0.5,0.8]:
    V=rho**np.abs(np.arange(7)[:,None]-np.arange(7)[None,:])
    G=np.einsum("ict,cd,tu,jdu->ij",K3,P5,V,K3,optimize=True)
    G=G/np.sqrt(np.diag(G)[:,None]*np.diag(G)[None,:])
    Cv.append(G)
    e=np.linalg.eigvalsh(G)[::-1]
    print("structured rho",rho,"energy at 10,20,40", [float(e[:i].sum()/e.sum()) for i in [10,20,40]],
          "top eig",np.round(e[:12],3))
C=0.5*Craw+0.5*Cv[1]
e,U=np.linalg.eigh(C); ix=np.argsort(e)[::-1]; e=e[ix];U=U[:,ix]
R=U*np.sqrt(np.maximum(e,1e-10))[None,:]
physical=(U/np.sqrt(np.maximum(e,1e-10))[None,:]).T@(K/gamma[:,None])
center=(U/np.sqrt(np.maximum(e,1e-10))[None,:]).T@((b-beta)/gamma)
A=F*gamma[None,:]
H=np.asarray(W["fc2_w"]).T@np.asarray(W["fc2_w"])
H=H+np.diag(np.diag(H));H*=128/np.trace(H)
Q=.25*np.eye(128)+.75*H
t=beta/gamma
p=ndtr(t);ph=np.exp(-.5*t*t)/np.sqrt(2*np.pi)
t0=float(np.average(t,weights=np.linalg.norm(A,axis=0)))
p0=float(ndtr(t0));ph0=float(np.exp(-.5*t0*t0)/np.sqrt(2*np.pi))
# Coefficients define products of stored weights; no example activations are used.
orders=np.arange(5)
src=np.stack([ph+t*p, p,ph/np.sqrt(2),-t*ph/np.sqrt(6),(t*t-1)*ph/np.sqrt(24)])
stu=np.array([ph0+t0*p0,p0,ph0/np.sqrt(2),-t0*ph0/np.sqrt(6),(t0*t0-1)*ph0/np.sqrt(24)])
Gout=A.T@Q@A
for m in orders:
    E=np.sum(Gout*src[m,:,None]*src[m,None,:]*C**m)
    print("weight tensor order",m,"squared norm",float(E))
print("basis physical reconstruction relative error",np.linalg.norm(R@physical-K/gamma[:,None])/np.linalg.norm(K/gamma[:,None]))
print("metric eigenvalues range",e.min(),e.max(),"student normalized bias",t0)
np.savez("/work/tensor_basis.npz",R=R,physical=physical,center=center,A=A,Q=Q,C=C,src=src,stu=stu,t0=t0,F=F,f=f,gamma=gamma,beta=beta,e=e,Craw=Craw,P5=P5)
