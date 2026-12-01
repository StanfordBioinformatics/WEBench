# WHY: Measure algebraic weight-tensor energies and build weight-derived metrics for compression.
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
D=np.load("/work/folded.npz"); K=D["K"]; F=D["F"]
gam=np.asarray(W["bn6_gamma"],dtype=float)
bet=np.asarray(W["bn6_beta"],dtype=float)
tau=bet/gam
B=F*gam[None,:]
phi=lambda t: np.exp(-t*t/2)/np.sqrt(2*np.pi)
def coeff(t,order=6):
    return np.stack([ndtr(t) if m==1 else phi(t)*eval_hermitenorm(m-2,-t)/np.sqrt(factorial(m))
                     for m in range(1,order+1)],axis=1)
a=coeff(tau)
G2=np.asarray(W["fc2_w"],dtype=float)
P=.5*np.eye(128)+.5*(G2.T@G2)/np.mean(np.sum(G2*G2,axis=0))
GG=B.T@P@B
K5=np.asarray(W["conv5_w"],dtype=float).reshape(128,-1)
C5=K5@K5.T
C5/=np.sqrt(np.outer(np.diag(C5),np.diag(C5)))
ga5=np.asarray(W["bn5_gamma"],dtype=float)
be5=np.asarray(W["bn5_beta"],dtype=float)
t5=be5/ga5
m5=ga5*(phi(t5)+t5*ndtr(t5))
v5=ga5**2*((1+t5*t5)*ndtr(t5)+t5*phi(t5))-m5*m5
S5=np.sqrt(v5[:,None]*v5[None,:])*(.5*C5+.5*np.eye(128))
e,Q=np.linalg.eigh(S5); L5=(Q*np.sqrt(np.maximum(e,1e-12)))@Q.T
R7=.5*np.eye(7)+.5*np.ones((7,7))
e,Q=np.linalg.eigh(R7); L7=(Q*np.sqrt(e))@Q.T
Kw=np.einsum("oip,ij,pq->ojq",K.reshape(128,128,7),L5,L7,optimize=True).reshape(128,-1)
Cs={}
for label, A in [("isotropic",K),("upstream_metric",Kw)]:
    U=A/np.linalg.norm(A,axis=1,keepdims=True)
    C=U@U.T
    Cs[label]=C
    print(label,"corr quantiles",np.quantile(C[np.triu_indices(128,1)],[0,.1,.5,.9,1]))
    en=[]
    for m in range(1,7):
        en.append(float(np.sum(GG*np.outer(a[:,m-1],a[:,m-1])*C**m)))
    print(label,"tensor squared norms",en,"relative to linear",np.asarray(en)/en[0])
    e=np.linalg.eigvalsh(C)[::-1]
    print(label,"metric top eigenvalues",e[:24],"smallest",e[-1])
np.savez("/work/geometry.npz",Ciso=Cs["isotropic"],Cup=Cs["upstream_metric"],B=B,a=a,P=P,
         gamma=gam,beta=bet,tau=tau,mean5=m5,var5=v5)
print("bn5 rectified marginal variance range",v5.min(),v5.max())
print("source threshold range",tau.min(),tau.max())
