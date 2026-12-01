# WHY: Measure class-contrast geometry and scale-invariant head-weight distances.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
H=np.load("/work/heads.npz"); R=np.load("/work/reference.npz")
A1,A2,B1,B2=[H[k] for k in ("A1","A2","B1","B2")]
R1,R2=R["R1"],R["R2"]
groups=[[0,1,3,4],[2,8,10,7],[5,6,9,11]]
C=np.zeros((3,12))
for k,g in enumerate(groups):
    C[k,g[:3]]=1/3
    C[k,g[3]]=-1
def cen(x):return x-x.mean(axis=0)
def co(x,y):return np.vdot(x,y)/np.linalg.norm(x)/np.linalg.norm(y)
rnorm=np.linalg.norm(R1,axis=1)
for name,X,Y in [("source",A1,A2),("reference",R1,R2)]+[(str(j),B1[j],B2[j]) for j in range(10)]:
    P=Y[:,:-1]@X
    norms=np.linalg.norm(X,axis=1)
    rcos=np.sum(X*R1,axis=1)/(norms*rnorm)
    # Positive row scaling is an exact ReLU-head parameter symmetry.
    Xn=X/norms[:,None]
    Yn=Y[:,:-1]*norms[None,:]
    Xr=R1/rnorm[:,None]; Yr=R2[:,:-1]*rnorm[None,:]
    print("\n",name)
    print("linear product row means",P[:,:-1].mean(axis=1))
    print("linear product within-group contrast means",(C@P)[:,:-1].mean(axis=1))
    print("fc2 within-group contrast means",(C@Y)[:,:-1].mean(axis=1))
    print("incoming row cosine quantiles",np.quantile(rcos,[0,.1,.25,.5,.75,.9,1]))
    print("scale-adjusted incoming/outgoing distances",np.linalg.norm(Xn-Xr),np.linalg.norm(cen(Yn)-cen(Yr)))
    print("fc1 row-mean norm",np.linalg.norm(X[:,:-1].mean(axis=1)))
    print("fc1 weight norm quantiles",np.quantile(norms,[0,.1,.5,.9,1]))
    print("group weight-product cos", [co(C[k]@P,C[k]@(R2[:,:-1]@R1)) for k in range(3)])
