# WHY: Construct an analytic camera inverse on conv1's fixed support using camera moments
# and weight-derived covariance. All objectives involve weights and covariance operators only.
import numpy as np
from scipy.special import roots_jacobi, roots_hermitenorm
from scipy.linalg import eigh
z=np.load("/work/source_weights.npz")
p=np.load("/work/statistical_prior.npz")
mu,C=p["mu"],p["C"]
ell,power=float(p["ell"]),float(p["power"])
A=z["cam_gain"][0]*z["cam_mix"]
blur=z["cam_blur"]
B=blur[:,None]*blur[None,:]
ac=np.convolve(blur,blur)
BB=ac[:,None]*ac[None,:]
def R(d):
    return np.exp(-(np.sqrt(np.sum(np.asarray(d,dtype=float)**2,axis=-1))/ell)**power)
o1=np.array([(h,w) for h in range(-5,6) for w in range(-5,6)])
o2=np.array([(h,w) for h in range(-10,11) for w in range(-10,11)])
def sb(d,order):
    o,k=(o1,B.ravel()) if order==1 else (o2,BB.ravel())
    d=np.asarray(d)
    return np.sum(R(d[...,None,:]+o)*k,axis=-1)
s0=float(sb(np.array([0,0]),2))
V=A@C@A.T*s0
mz=A@mu
vz=np.diag(V)
row=A.sum(1)
my=[]; slopes=[]; residual=[]; sensor=[]
ng,gw=roots_hermitenorm(40); gw=gw/np.sqrt(2*np.pi)
print("blurred scalar variance factor:",s0)
for c in range(3):
    lo=.5-.5*row[c]; hi=.5+.5*row[c]
    um=.5+.25*mz[c]; uv=vz[c]/16
    tm=(um-lo)/(hi-lo); tv=uv/(hi-lo)**2
    concentration=tm*(1-tm)/tv-1
    alpha=tm*concentration; beta=(1-tm)*concentration
    nodes,weights=roots_jacobi(100,beta-1,alpha-1)
    weights=weights/weights.sum()
    u=lo+(hi-lo)*(nodes+1)/2
    zz=4*(u-.5)
    sig=np.sqrt(z["cam_noise"][0]**2+z["cam_noise"][1]**2*u)
    v=np.clip(u[:,None]+sig[:,None]*ng,0,1)
    out=2*((2*v)**z["cam_gamma"][c]-1)
    cond=out@gw
    condvar=(out*out)@gw-cond*cond
    m=np.dot(weights,cond)
    slope=np.dot(weights,(zz-mz[c])*(cond-m))/vz[c]
    nonlinear=np.dot(weights,(cond-m)**2)-slope*slope*vz[c]
    sn=np.dot(weights,condvar)
    my.append(m); slopes.append(slope); residual.append(max(0,nonlinear)); sensor.append(sn)
    print("channel",c,"u beta",alpha,beta,
          "mean output",m,"slope",slope,"nonlinear variance",nonlinear,"sensor variance",sn)
my=np.array(my); slopes=np.array(slopes); residual=np.array(residual); sensor=np.array(sensor)
coords=np.array([(h,w) for h in range(-1,2) for w in range(-2,3)])
delta=coords[:,None,:]-coords[None,:,:]
R0=R(delta); R1=sb(delta,1); R2=sb(delta,2)
D=np.diag(slopes)
L=D@A@C@A.T@D
Corr=V/np.sqrt(np.diag(V)[:,None]*np.diag(V)[None,:])
NL=np.sqrt(residual[:,None]*residual[None,:])*Corr**2
P=np.einsum("cd,pq->cpdq",L,R2).reshape(45,45)
P+=np.einsum("cd,pq->cpdq",NL,(R2/s0)**2).reshape(45,45)
P+=np.diag(np.repeat(sensor,15))
Cxy=np.einsum("cd,pq->cpdq",C@A.T@D,R1).reshape(45,45)
Sx=np.einsum("cd,pq->cpdq",C,R0).reshape(45,45)
W1=z["conv1_w"].reshape(32,45)
cross=W1@Cxy
K=np.linalg.solve(P,cross.T).T
S=W1@Sx@W1.T
Q=K@P@K.T
v=np.diag(S); q=np.diag(Q)
print("analytic squared correlations:",np.round(q/v,3))
print("mean squared correlation:",float(np.mean(q/v)))
def sympow(m,exp,floor=1e-11):
    val,vec=eigh((m+m.T)/2)
    return (vec*np.maximum(val,floor)**exp)@vec.T
Ss=sympow(S,.5)
T=Ss@sympow(Ss@Q@Ss,-.5)@Ss
Kdiag=K*np.sqrt(v/q)[:,None]
Kfull=T@K
for name,Kc in [("mmse",K),("diagonal",Kdiag),("full",Kfull)]:
    cov=Kc@P@Kc.T
    err=np.trace(S+cov-2*Kc@cross.T)
    print(name,"norm",np.linalg.norm(Kc),"max coefficient",np.max(abs(Kc)),
          "analytic operator MSE",err,"covariance error",np.linalg.norm(cov-S)/np.linalg.norm(S))
print("source covariance eigenvalues",np.round(eigh(S,eigvals_only=True),5))
print("full matching transform range",T.min(),T.max(),
      "offdiagonal rms",np.sqrt(np.mean((T-np.diag(np.diag(T)))**2)))
np.savez("/work/analytic_inverse.npz",mu=mu,C=C,A=A,my=my,slopes=slopes,
         nonlinear=residual,sensor=sensor,S=S,Q=Q,P=P,cross=cross,
         Kmmse=K,Kdiag=Kdiag,Kfull=Kfull,T=T,s0=s0)
