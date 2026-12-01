# WHY: Separate head weight components aligned with dominant frozen-trunk weight subspaces from their orthogonal complements.
import numpy as np
d=np.load("/work/head.npz")
F,b,A,a=(d[k] for k in ("F","b","A","a"))
K=np.asarray(W["conv6_w"]).reshape(128,-1)
K=K/np.linalg.norm(K,axis=1,keepdims=True)
E,U=np.linalg.eigh(K@K.T)
U=U[:,::-1]
X=np.c_[np.ones(128),F.T]
pinv=np.linalg.pinv(X)
inv=np.linalg.inv(X.T@X)
np.set_printoptions(precision=4,suppress=True,linewidth=190)
Y={}
for k in [0,4,6,8,10,12,16,24,32,48,64]:
    u=np.ones(128)
    u=u-U[:,:k]@(U[:,:k].T@u)
    fraction=np.linalg.norm(u)/np.sqrt(128)
    u=u/np.linalg.norm(u)
    y=A@u/np.sqrt(128)
    Y[f"y{k}"]=y
    coef=pinv@y
    resid=y-X@coef
    se=np.sqrt(np.diag(inv)*(resid@resid)/(128-13))
    print("removed",k,"uniform direction retained",round(fraction,3),"y std",round(y.std(),5),"resid std",round(resid.std(),5))
    print(" coef",coef[1:])
    print(" t   ",coef[1:]/se[1:])
np.savez("/work/projected_weight_summaries.npz",**Y)
