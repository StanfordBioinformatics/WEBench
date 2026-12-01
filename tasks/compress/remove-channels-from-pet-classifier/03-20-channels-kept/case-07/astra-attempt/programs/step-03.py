# WHY: Analyze weight-only tensor structure and BN parameters; no inputs or activations are evaluated.
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
D=np.load("/work/source_weights.npz")
for l in (4,5,6):
    for key in ("gamma","beta","mean","var"):
        v=D[f"bn{l}_{key}"].astype(float)
        print(f"bn{l}_{key}:",np.round(np.percentile(v,[0,10,50,90,100]),4))
sig=np.abs(D["bn6_gamma"].astype(float))
mu=D["bn6_beta"].astype(float)
s=D["bn6_gamma"].astype(float)/np.sqrt(D["bn6_var"].astype(float)+1e-5)
A=D["conv6_w"].astype(float).reshape(128,-1)*s[:,None]
b=(D["conv6_b"]-D["bn6_mean"])*s+mu
F=D["fc1_w"].astype(float)
n=np.linalg.norm(A,axis=1)
U=A/n[:,None]
C=np.clip(U@U.T,-1,1)
t=mu/sig
phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
q=ndtr(t)
m=sig*phi+mu*q
print("BN6 beta/gamma:",np.round(np.percentile(t,[0,10,50,90,100]),4))
print("Linear slope percentiles:",np.percentile(q,[0,10,50,90,100]))
print("F times BN-derived ReLU constant:",np.round(np.percentile(F@(sig*phi),[0,10,50,90,100]),4))
print("F column cosine versus filter cosine correlation:",
      np.corrcoef(C[np.triu_indices(128,1)],
                  ((F.T@F)/np.outer(np.linalg.norm(F,axis=0),np.linalg.norm(F,axis=0)))[np.triu_indices(128,1)])[0,1])
Ks=[]
for p in range(1,9):
    coeff=sig*q if p==1 else sig*phi*eval_hermitenorm(p-2,-t)/np.sqrt(factorial(p))
    K=coeff[:,None]*coeff[None,:]*C**p
    H=F@K@F.T
    ev=np.maximum(np.linalg.eigvalsh(H)[::-1],0)
    print(f"Degree {p}: squared norm {np.trace(H):.5f}, top eigenvalues",np.round(ev[:12],4),
          "top20 fraction",ev[:20].sum()/ev.sum())
    Ks.append(K)
K=sum(Ks)
ev=np.linalg.eigvalsh(F@K@F.T)[::-1]
print("Combined eigenvalues:",np.round(ev[:30],4))
print("Combined top10,20 energy fractions:",ev[:10].sum()/ev.sum(),ev[:20].sum()/ev.sum())
print("Linear folded map spectrum:",np.round(np.linalg.svd((F*q)@A,compute_uv=False)[:30],4))
np.savez("/work/analysis_weights.npz",A=A,b=b,F=F,U=U,C=C,sig=sig,mu=mu,q=q,m=m,K=K)
