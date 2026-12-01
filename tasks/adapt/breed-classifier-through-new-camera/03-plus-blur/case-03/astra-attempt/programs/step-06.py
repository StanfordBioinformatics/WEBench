# WHY: Compute a DC-preserving, joint Gram normalization using weight-tensor geometry only.
import numpy as np
from scipy.linalg import eigh
D=np.load("/work/operator_design.npz")
K,L,base=D["K"],D["L"],D["base"]
G,H,J,col=D["G"],D["H"],D["J"],D["colour"]
res=L-base
def gram(X,M,Y):
    return np.einsum("icp,pq,cd,jdq->ij",X,M,col,Y)
Gs=gram(K,J,K)
Gb=gram(base,G,base)
Rp=gram(res,G,res)
Rs=(Gs-Gb)
Rs=(Rs+Rs.T)/2
Rp=(Rp+Rp.T)/2
def matrix_power(X,p):
    val,vec=eigh((X+X.T)/2)
    if np.min(val)<=0:
        raise ValueError(("nonpositive eigenvalue",val[:4]))
    return (vec*val**p)@vec.T
sqrt_s=matrix_power(Rs,.5)
T=sqrt_s@matrix_power(sqrt_s@Rp@sqrt_s,-.5)@sqrt_s
Lg=base+np.einsum("ij,jcp->icp",T,res)
print("source residual Gram eigenvalue range",np.linalg.eigvalsh(Rs)[[0,-1]])
print("projected residual Gram eigenvalue range",np.linalg.eigvalsh(Rp)[[0,-1]])
print("Gram normalization eigenvalue range",np.linalg.eigvalsh(T)[[0,-1]])
print("Gram relative discrepancy",np.linalg.norm(gram(Lg,G,Lg)-Gs)/np.linalg.norm(Gs))
print("DC maximum discrepancy",np.max(np.abs(Lg.sum(axis=2)-K.sum(axis=2))))
for title,X in [("projection",L),
                ("per-filter norm restoration",base+D["restoration"][:,None,None]*res),
                ("joint Gram restoration",Lg)]:
    covariance=gram(X,G,X)
    xc=gram(X,H,K)
    err=np.trace(covariance+Gs-xc-xc.T)
    print(title,"norm",np.linalg.norm(X),"maxabs",np.max(np.abs(X)),
          "relative operator error",np.sqrt(err/np.trace(Gs)),
          "relative Gram discrepancy",np.linalg.norm(covariance-Gs)/np.linalg.norm(Gs))
np.savez("/work/gram_design.npz",L=Lg,transform=T)
