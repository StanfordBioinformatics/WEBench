# WHY: Compare weight Gram matrices and analytically assess a fault-direction correction; the objective uses supplied weights only.
import numpy as np
from scipy.optimize import minimize_scalar
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; B=D["fc2_w"]; T=D["conv6_w"].reshape(128,-1)
n=128; one=np.ones(n)
v=np.zeros(12);v[[0,3,6,7,8,10]]=-1;v[[1,2]]=3;v/=np.linalg.norm(v)
q=v@B; q-=q.mean()
np.set_printoptions(precision=5,suppress=True,linewidth=180)
Ts={"raw":T,"normed":T/np.linalg.norm(T,axis=1,keepdims=True),
    "spatial":D["conv6_w"].sum((2,3))}
mask=~np.eye(n,dtype=bool)
def corr(a,b):
    return np.corrcoef(a[mask],b[mask])[0,1]
for name,t in Ts.items():
    K=t@t.T
    print(name,"base Gram corr",corr(A.T@A,K),
          "mean-direction A,C",np.linalg.norm(A@one/np.sqrt(n)),np.linalg.norm(t.T@one/np.sqrt(n)))
    def loss(x,ret=False):
        Z=A-x*np.outer(q,one)
        G=Z.T@Z
        X=np.column_stack([np.ones(mask.sum()),K[mask]])
        co=np.linalg.lstsq(X,G[mask],rcond=None)[0]
        res=G[mask]-X@co
        return (np.mean(res**2),co,corr(G,K)) if ret else np.mean(res**2)
    opt=minimize_scalar(loss,bounds=(-.15,.4),method="bounded")
    print("best scalar",opt.x,loss(opt.x,True))
    print("fixed scalar diagnostics",[(t,loss(t,True)) for t in [0,.08,.12,.16,.20,.25]])
# Compare Gram structure without the common input axis.
P=np.eye(n)-np.outer(one,one)/n
for name,t in Ts.items():
    print("centered",name,corr(P@A.T@A@P,P@t@t.T@P))
