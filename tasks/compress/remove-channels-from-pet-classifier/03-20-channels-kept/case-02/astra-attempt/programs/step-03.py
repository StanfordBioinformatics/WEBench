# WHY: Prepare BN-normalized weight directions and a downstream weight metric for algebraic tensor compression; no inputs or activations are evaluated.
import numpy as np
from scipy.special import ndtr
D=np.load("/work/folded.npz"); A=D["A"]; F=D["F"]; b=D["b"]; d=D["d"]
gam=np.asarray(W["bn6_gamma"],dtype=np.float64)
bet=np.asarray(W["bn6_beta"],dtype=np.float64)
raw=A/np.linalg.norm(A,axis=1)[:,None]
R=raw@raw.T
ev,Q=np.linalg.eigh(R)
U=(Q*np.sqrt(np.maximum(ev,1e-12)))@Q.T
# Metric on fc1 rows based on the fixed classifier's centered weight Gram.
C=np.asarray(W["fc2_w"],dtype=np.float64)
C=C-C.mean(axis=0,keepdims=True)
M=C.T@C+np.diag(np.sum(C*C,axis=0))
M=M/(np.trace(M)/128)
em,qm=np.linalg.eigh(M)
L=(qm*np.sqrt(np.maximum(em,1e-12)))@qm.T
t=bet/gam
phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
coef=np.stack([gam*ndtr(t),gam*phi/np.sqrt(2),
               -gam*t*phi/np.sqrt(6),
               gam*(t*t-1)*phi/np.sqrt(24)])
mu=gam*(phi+t*ndtr(t))
importance=np.sum((L@F)**2,axis=0)*gam**2
tn=float(np.sum(importance*t)/np.sum(importance))
phin=np.exp(-tn*tn/2)/np.sqrt(2*np.pi)
cn=np.array([ndtr(tn),phin/np.sqrt(2),-tn*phin/np.sqrt(6),
             (tn*tn-1)*phin/np.sqrt(24)])
mun=phin+tn*ndtr(tn)
print("BN-normalized Gram eigenvalue range",ev[0],ev[-1])
print("Fixed compressed bias/std ratio",tn,"constant term",mun)
print("Source constant-term range",mu.min(),mu.max())
for p in range(1,5):
    Z=L@(F*coef[p-1][None,:])
    energy=np.sum((Z.T@Z)*R**p)
    print("Contracted tensor degree",p,"squared norm",energy)
T=A.reshape(128,128,7)
tap=np.einsum("oik,oil->kl",T,T)
print("Conv6 vertical-tap weight correlation:\n",np.round(tap/np.sqrt(np.outer(np.diag(tap),np.diag(tap))),3))
np.savez("/work/tensor_setup.npz",U=U,R=R,L=L,M=M,coef=coef,mu=mu,
         cn=cn,mun=mun,tn=tn,gam=gam,bet=bet,A=A,b=b,F=F,d=d)
