# WHY: Measure algebraic alignment and stored BN parameters to guide weight-only compression.
import numpy as np
from scipy.linalg import svdvals
F=np.asarray(W["conv6_w"],dtype=np.float64).reshape(128,-1)
g=np.asarray(W["bn6_gamma"],dtype=np.float64)
v=np.asarray(W["bn6_var"],dtype=np.float64)
s=g/np.sqrt(v+1e-5)
F=s[:,None]*F
b=s*(W["conv6_b"]-W["bn6_mean"])+W["bn6_beta"]
C=np.asarray(W["fc1_w"],dtype=np.float64)
D=np.asarray(W["fc2_w"],dtype=np.float64)
for l in (5,6):
    for name in ("gamma","beta","mean","var"):
        a=np.asarray(W[f"bn{l}_{name}"])
        print(f"bn{l}_{name}",np.quantile(a,[0,.1,.25,.5,.75,.9,1]))
for name,A in (("F",F),("C",C),("C F",C@F),("D C F",D@C@F),("D",D)):
    sv=svdvals(A)
    e=np.cumsum(sv**2)/sum(sv**2)
    print(name,"top sv",sv[:30],"\nenergy at 7,14,20,28:",e[np.array([7,14,20,28])-1])
cf=F@F.T/np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1))
cc=C.T@C/np.outer(np.linalg.norm(C,axis=0),np.linalg.norm(C,axis=0))
ids=np.triu_indices(128,1)
print("filter/fc1 pair correlation",np.corrcoef(cf[ids],cc[ids]))
print("fc1 sign fractions",np.mean(C>0),"fc2",np.mean(D>0))
print("fc1 row sums",np.quantile(C.sum(1),[0,.1,.5,.9,1]))
print("fc2 row sums",np.quantile(D.sum(1),[0,.1,.5,.9,1]))
print("fc2 bias",W["fc2_b"])
np.savez("/work/algebra.npz",F=F,b=b,C=C,D=D,s=s)
