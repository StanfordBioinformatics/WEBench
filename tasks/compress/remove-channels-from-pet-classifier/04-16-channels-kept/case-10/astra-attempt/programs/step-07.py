# WHY: Compare weight-derived covariance metrics against the supplied BN variance tensors, without network execution.
import numpy as np
from scipy.special import ndtr
from scipy.optimize import minimize
d=np.load("/work/folded.npz")
A=d["A"].reshape(128,128,7)
gamma6=np.abs(np.asarray(W["bn6_gamma"],dtype=np.float64))
g5=np.abs(np.asarray(W["bn5_gamma"],dtype=np.float64))
t5=np.asarray(W["bn5_beta"],dtype=np.float64)/g5
ph=np.exp(-t5*t5/2)/np.sqrt(2*np.pi)
p5=ndtr(t5)
m5=g5*(ph+t5*p5)
v5=g5*g5*((1+t5*t5)*p5+t5*ph)-m5*m5
L=np.asarray(W["conv5_w"],dtype=np.float64).reshape(128,96,7)
scale4=np.sqrt(np.asarray(W["bn3_gamma"],dtype=np.float64)**2+np.asarray(W["bn4_gamma"],dtype=np.float64)**2)
L=(L*scale4[None,:,None]).reshape(128,-1)
L/=np.linalg.norm(L,axis=1)[:,None]
G=L@L.T
coefs=[p5,ph/np.sqrt(2),-t5*ph/np.sqrt(6),(t5*t5-1)*ph/np.sqrt(24)]
C5=sum(np.outer(g5*c,g5*c)*G**m for m,c in enumerate(coefs,1))
C5+=np.diag(v5-np.diag(C5))
D5=np.diag(v5)
p=np.array([5,6,7,8,7,6,5],dtype=np.float64)/8
offset=np.arange(-3,4)
valid=((np.arange(8)[:,None]+offset[None,:])>=0)&((np.arange(8)[:,None]+offset[None,:])<8)
P=valid.astype(float).T@valid.astype(float)/8
dist=np.abs(offset[:,None]-offset[None,:])
# Precontract only weight arrays; no convolution or hidden activation is computed.
qd=np.einsum("ict,cd,ids->its",A,D5,A,optimize=True)
qc=np.einsum("ict,cd,ids->its",A,C5,A,optimize=True)
am=np.einsum("ict,c->it",A,m5)
padvar=np.einsum("it,ts,is->i",am,P-np.outer(p,p),am)
def predicted(par):
    rho,eta,alpha=par
    K=P*rho**dist
    return alpha*np.einsum("its,ts->i",(1-eta)*qd+eta*qc,K)+padvar
def objective(par):
    ratio=predicted(par)/gamma6**2
    return np.mean((ratio-1)**2)+0.01*np.log(par[2])**2
for rho in [0,.25,.5,.75,.95]:
    for eta in [0,1]:
        v=predicted([rho,eta,1])
        print("rho eta",rho,eta,"variance ratio median",np.median(v/gamma6**2),
              "relative mse",np.mean((v/gamma6**2-1)**2),
              "variance correlation",np.corrcoef(v,gamma6**2)[0,1])
best=None
for rho in [.1,.5,.9]:
    r=minimize(objective,[rho,.5,1],method="L-BFGS-B",
               bounds=[(0,.99),(0,1),(.3,3)],options={"ftol":1e-13,"gtol":1e-9})
    if best is None or r.fun<best.fun: best=r
print("best BN-only metric parameters",best.x,"objective",best.fun)
print("variance ratios",np.quantile(predicted(best.x)/gamma6**2,[0,.1,.5,.9,1]))
rho,eta,alpha=best.x
Cpatch=alpha*np.einsum("cd,ts->ctds",(1-eta)*D5+eta*C5,P*rho**dist)
Cpatch+=np.einsum("c,d,ts->ctds",m5,m5,P-np.outer(p,p))
Cpatch=Cpatch.reshape(896,896)
Af=A.reshape(128,896)
K=Af@Cpatch@Af.T
sd=np.sqrt(np.diag(K))
K/=np.outer(sd,sd)
print("new correlation quantiles",np.quantile(K[np.triu_indices(128,1)],[0,.1,.5,.9,1]))
print("new metric eigenvalues",np.linalg.eigvalsh(K)[::-1][:24])
np.savez("/work/upstream_metric.npz",K=K,Cpatch=Cpatch,parameters=best.x,
         predicted_variance=predicted(best.x))
