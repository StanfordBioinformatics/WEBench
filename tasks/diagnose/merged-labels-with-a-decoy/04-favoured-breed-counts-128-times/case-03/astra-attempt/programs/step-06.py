# WHY: Regress weight summaries onto other weight tensors, as an inter-layer diagnostic only.
import numpy as np
z=np.load("/work/head.npz")
A,b,F,d=(z[k] for k in ("A","b","F","d"))
np.set_printoptions(precision=6,suppress=True,linewidth=200)
u=np.ones(128)/np.sqrt(128)
X=np.column_stack([np.ones(128),A.T])
for name,y in [("fc1 row mean",F.mean(axis=1)),("fc1 bias",d),
               ("fc1 row median",np.median(F,axis=1))]:
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    residual=y-X@coef
    se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*np.sum(residual**2)/(128-13))
    print(name)
    print("intercept",coef[0],"class coefficients",coef[1:])
    print("standard errors",se[1:])
    print("R-squared",1-np.sum(residual**2)/np.sum((y-y.mean())**2))
U,S,Vt=np.linalg.svd(F,full_matrices=False)
print("fc1 singular-direction overlaps with uniform input direction",Vt[:20]@u)
print("Fraction of row-mean energy supported by fc2 span",
      np.linalg.norm(X@np.linalg.lstsq(X,F.mean(axis=1),rcond=None)[0])**2/np.linalg.norm(F.mean(axis=1))**2)
for name,ids,target in [("A",[0,1,3,6],6),("B",[2,7,8,10],8),("C",[4,5,9,11],4)]:
    v=A[target]-A[[i for i in ids if i!=target]].mean(axis=0)
    print(name,"group-contrast / fc1 mean correlation",np.corrcoef(v,F.mean(axis=1))[0,1])
