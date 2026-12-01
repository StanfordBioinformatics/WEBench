# WHY: Estimate class-specific incoming drift coefficients from weight statistics, regularized toward the known mislabelling mechanism.
import numpy as np
from scipy.optimize import lsq_linear
D=np.load("/work/weights.npz"); A=D["fc1_w"]; B=D["fc2_w"]; b=D["fc1_b"]
m=A.mean(1); rn=np.linalg.norm(A-m[:,None],axis=1)
bn=np.linalg.norm(B-B.mean(0),axis=0)
vict=[3,8,10,0,1,7]; dest=[2,2,2,4,4,4]
off=np.zeros(12);off[vict]=.025;off[[2,4]]=-.008
Bmid=B+off[:,None]/2
T=np.array([Bmid[d]-Bmid[v] for v,d in zip(vict,dest)]).T
base=np.column_stack([np.ones(128),(rn-.72)/.05,(bn-.25)/.05])
G=np.column_stack([T[:,:3].sum(1),T[:,3:].sum(1)])
p0=np.linalg.lstsq(np.column_stack([base,G]),m,rcond=None)[0]
prior=np.repeat(p0[-2:],3)
print("order",vict,"equal-group prior",prior)
for lam in [0,.02,.05,.1,.2,.5]:
    Z=np.column_stack([base,T])
    Y=np.r_[m,np.sqrt(lam)*prior]
    ZZ=np.vstack([Z,np.column_stack([np.zeros((6,3)),np.sqrt(lam)*np.eye(6)])])
    p=np.linalg.lstsq(ZZ,Y,rcond=None)[0]
    pred=Z@p; u=T@p[3:]
    print("ridge",lam,"base",np.round(p[:3],6),"coeff",np.round(p[3:],6),
          "res sd",np.std(m-pred),"shift mean,std",u.mean(),u.std())
# Full breed contrasts, for diagnostic use only.
Bc=Bmid-Bmid.mean(0)
Z=np.column_stack([base,Bc.T])
for lam in [.1,.5,1]:
    target=np.zeros(12)
    for v,d,pp in zip(vict,dest,prior): target[d]+=pp;target[v]-=pp
    ZZ=np.vstack([Z,np.column_stack([np.zeros((12,3)),np.sqrt(lam)*np.eye(12)])])
    p=np.linalg.lstsq(ZZ,np.r_[m,np.sqrt(lam)*target],rcond=None)[0]
    print("all-breed ridge",lam,"coeff",np.round(p[3:],5),"res sd",np.std(m-Z@p))
