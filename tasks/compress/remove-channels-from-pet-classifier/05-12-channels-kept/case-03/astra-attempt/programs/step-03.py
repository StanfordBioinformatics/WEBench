# WHY: Analyze weight-tensor contractions and the exact linear pooling geometry,
# without evaluating the network on any input.
import numpy as np
from scipy.special import ndtr
D=np.load("/work/analysis.npz")
A,b,F=D["A"],D["b"],D["F"]
gamma=np.asarray(W["bn6_gamma"],float)
beta=np.asarray(W["bn6_beta"],float)
t=beta/gamma
q=ndtr(t)
phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
N=A/np.linalg.norm(A,axis=1)[:,None]
G=N@N.T
coefs=[gamma*q, gamma*phi/np.sqrt(2),
       -gamma*t*phi/np.sqrt(6),
       gamma*(t*t-1)*phi/np.sqrt(24)]
for name,H in [("fc1",F),("fc2_fc1",np.asarray(W["fc2_w"],float)@F)]:
    ns=[]
    for p,c in enumerate(coefs,1):
        ns.append(np.einsum('ai,ij,aj->',H*c,G**p,H*c))
    print(name,"degree 1..4 tensor squared norms",ns,"ratios",np.array(ns)/ns[0])
print("conv6 positive/negative pair cosines",np.quantile(np.min(G+np.eye(128)*2,axis=1),[0,.25,.5,.75,1]))
# P[t,r] is the number (0 or 1) of occurrences of input row r for kernel tap t,
# after summing valid output rows. The factor 1/8 is left separate.
P=np.array([[float(0 <= r-j+3 < 8) for r in range(8)] for j in range(7)])
print("pooling matrix",P)
print("pooling metric singular values",np.linalg.svd(P,compute_uv=False))
M=((F*q)@A).reshape(128,128,7)
for rho in [0.,0.5,0.9,1.]:
    C=(1-rho)*np.eye(8)+rho*np.ones((8,8))
    eig,vec=np.linalg.eigh(P@C@P.T)
    L=(vec*np.sqrt(np.maximum(eig,0)))@vec.T
    Mw=np.einsum("oit,ts->ois",M,L).reshape(128,-1)
    sv=np.linalg.svd(Mw,compute_uv=False)
    print("pool metric spatial correlation",rho,"singular",sv[:16],
          "fraction12",np.sum(sv[:12]**2)/np.sum(sv**2))
np.savez("/work/moment_constants.npz",gamma=gamma,beta=beta,q=q,phi=phi,P=P)
