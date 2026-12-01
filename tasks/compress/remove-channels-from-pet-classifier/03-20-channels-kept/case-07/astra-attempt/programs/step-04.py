# WHY: Compute covariance-like weight metrics and pooling geometry solely from supplied tensors.
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
D=np.load("/work/source_weights.npz")
Z=np.load("/work/analysis_weights.npz")
A=Z["A"]; F=Z["F"]; sig=Z["sig"]; mu=Z["mu"]
B5=D["conv5_w"].astype(float).reshape(128,-1)
B5=B5/np.linalg.norm(B5,axis=1)[:,None]
C5=np.clip(B5@B5.T,-1,1)
sig5=np.abs(D["bn5_gamma"].astype(float)); t5=D["bn5_beta"]/sig5
phi5=np.exp(-t5*t5/2)/np.sqrt(2*np.pi)
K5=np.zeros((128,128))
for p in range(1,13):
    a=sig5*ndtr(t5) if p==1 else sig5*phi5*eval_hermitenorm(p-2,-t5)/np.sqrt(factorial(p))
    K5+=np.outer(a,a)*C5**p
K5+=np.diag(np.maximum(0, sig5**2*((1+t5*t5)*ndtr(t5)+t5*phi5)
                              -(sig5*phi5+D["bn5_beta"]*ndtr(t5))**2-np.diag(K5)))
Ac=A.reshape(128,128,7)
G5=np.einsum("ict,cd,jdt->ij",Ac,K5,Ac,optimize=True)
C6=G5/np.sqrt(np.outer(np.diag(G5),np.diag(G5)))
C0=Z["C"]
print("Layer5 covariance-like matrix eigenvalues:",np.round(np.linalg.eigvalsh(K5)[::-1][:20],4))
print("Correlation between raw and layer5-weighted layer6 Gram entries:",
      np.corrcoef(C0[np.triu_indices(128,1)],C6[np.triu_indices(128,1)])[0,1])
print("BN6 sigma/model-filter-scale ratios raw:",
      np.percentile(sig/np.linalg.norm(A,axis=1),[0,10,50,90,100]))
print("BN6 sigma/model-filter-scale ratios layer5 weighted:",
      np.percentile(sig/np.sqrt(np.diag(G5)),[0,10,50,90,100]))
print("Vertical kernel energy fractions:",
      np.sum(Ac**2,axis=(0,1))/np.sum(Ac**2))
print("Conv6 spatially constant component fraction:",
      np.sum(Ac.sum(2)**2)/7/np.sum(Ac**2))
R=np.array([[float(0<=r-t+3<8)/8 for r in range(8)] for t in range(7)])
Ap=np.einsum("ict,tr->icr",Ac,R).reshape(128,-1)
for name,G in [("raw",C0),("layer5 metric",C6),("pooled raw",Ap@Ap.T)]:
    if name=="pooled raw":
        scale=np.linalg.norm(A,axis=1)
        G=G/np.outer(scale,scale)
    a=sig*Z["q"]
    ev=np.linalg.eigvalsh((F*a)@G@(F*a).T)[::-1]
    print(name,"linear spectrum",np.round(ev[:16],4),"top10 fraction",ev[:10].sum()/ev.sum())
np.savez("/work/weight_metrics.npz",C0=C0,C5=C5,K5=K5,C6=C6,Rpool=R)
