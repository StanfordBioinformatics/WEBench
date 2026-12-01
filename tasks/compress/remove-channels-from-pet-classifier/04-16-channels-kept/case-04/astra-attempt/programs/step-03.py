# WHY: Compare first- and second-order path-weight tensors using only weight contractions.
import numpy as np
from scipy.special import ndtr
z=np.load("/work/folded.npz")
A,b,B,c,C,gamma,beta=[z[n] for n in ["A","b","B","c","C","gamma","beta"]]
U=A/np.linalg.norm(A,axis=1)[:,None]
R=U@U.T
p=ndtr(beta/gamma)
phi=np.exp(-.5*(beta/gamma)**2)/np.sqrt(2*np.pi)
D1=B*(gamma*p)[None,:]
D2=B*(gamma*phi/np.sqrt(2))[None,:]
T1=D1@R@D1.T
T2=D2@(R**2)@D2.T
for name,T in [("first-order",T1),("second-order",T2)]:
    eig=np.linalg.eigvalsh(T)[::-1]
    eig=np.maximum(eig,0)
    print(name,"squared tensor norm",np.trace(T),
          "top eigenvalues",eig[:20])
    print("retained",[(k,float(eig[:k].sum()/eig.sum())) for k in [1,4,8,12,16]])
    print("fc2-weighted squared norm",np.trace(C@T@C.T))
print("B column-sum norm",np.linalg.norm(B.sum(1)))
print("B Frobenius norm",np.linalg.norm(B))
print("B gamma column-sum norm",np.linalg.norm(B@gamma))
print("second-order common-direction fraction",
      np.linalg.norm(D2@np.ones(128))**2/(A.shape[1]*np.trace(T2)))
print("fc1 bias quantiles",np.quantile(c,[0,.25,.5,.75,1]))
print("weight contraction with BN rectification constant",
      np.quantile(B@(gamma*phi),[0,.1,.25,.5,.75,.9,1]))
print("first-order scaled BA retained spectrum")
s=np.linalg.svd((B*p[None,:])@A,compute_uv=False)
print([(k,float((s[:k]**2).sum()/(s**2).sum())) for k in [8,10,12,14,16]])
