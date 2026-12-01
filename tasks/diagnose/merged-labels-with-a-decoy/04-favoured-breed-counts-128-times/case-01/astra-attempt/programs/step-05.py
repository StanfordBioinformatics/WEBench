# WHY: Project fc1 weights along directions derived from frozen trunk weights, then compare those projections with fc2 weights.
import numpy as np
from scipy.linalg import solve
d=np.load("/work/head.npz")
F,b,A,a=(d[k] for k in ("F","b","A","a"))
K=np.asarray(W["conv6_w"]).reshape(128,-1)
q=np.asarray(W["attn_q"])
b6=np.asarray(W["conv6_b"])
norm=np.linalg.norm(K,axis=1)
C=K@K.T
Cn=C/norm[:,None]/norm[None,:]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("conv6 normalized covariance eigenvalues",np.linalg.eigvalsh(Cn)[-16:])
directions={"ones":np.ones(128),"q":q,"norm":norm,"inverse_norm":1/norm,"bias":b6,
            "positive_bias":np.maximum(b6,0),"positive_q":np.maximum(q,0)}
for ridge in [.1,1,10]:
    directions[f"inv_cov_{ridge}"]=solve(Cn+ridge*np.eye(128),np.ones(128),assume_a="pos")
X=np.c_[np.ones(128),F.T]
for name,u in directions.items():
    u=u/np.linalg.norm(u)
    y=A@u/np.sqrt(128)
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    resid=y-X@coef
    se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*(resid@resid)/(128-13))
    print(name, "coef",coef[1:],"t",coef[1:]/se[1:])
    print("  raw projections",F@y,"std",y.std())
np.savez("/work/trunk_directions.npz",**directions)
