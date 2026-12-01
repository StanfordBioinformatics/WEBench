# WHY: Remove fc1 structure predictable from the frozen trunk's weight covariance, then inspect remaining class alignment.
import numpy as np
from scipy.linalg import null_space
H=np.load("/work/head.npz")
U,a,V,b=[H[k] for k in ["U","a","V","b"]]
F=np.asarray(W["conv6_w"]).reshape(128,-1)
G=F@F.T
K=U.T@U
d=np.ones(128)/np.sqrt(128)
B=null_space(d[None,:])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
mask=~np.eye(128,dtype=bool)
for norm in [False,True]:
    G0=G/np.sqrt(np.outer(np.diag(G),np.diag(G))) if norm else G
    alpha=np.sum(K[mask]*G0[mask])/np.sum(G0[mask]**2)
    beta=np.mean(np.diag(K-alpha*G0))
    print("normalized",norm,"alpha,beta",alpha,beta,"suggested ridge",beta/alpha)
    for ridge in [beta/alpha,.03,.1,.2,.4,.8]:
        pred_dir=B@np.linalg.solve(B.T@G0@B+ridge*np.eye(127),B.T@G0@d)
        r=d-pred_dir
        y=U@r/np.sqrt(128)
        X=np.c_[np.ones(128),V.T]
        co=np.linalg.lstsq(X,y,rcond=None)[0]
        resid=y-X@co
        se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*np.sum(resid**2)/(128-13))
        print("ridge",round(ridge,4),"direction norm",np.linalg.norm(r),
              "residual sd",resid.std(),"coef",co[1:])
        print("coef/error",co[1:]/se[1:])
        # Fixed group-merge contrasts as weight-only explanatory directions.
        T=np.array([3*V[4]-V[[0,1,7]].sum(0),
                    3*V[8]-V[[2,3,10]].sum(0),
                    3*V[6]-V[[5,9,11]].sum(0)]).T
        Xg=np.c_[np.ones(128),T]
        cg=np.linalg.lstsq(Xg,y,rcond=None)[0]
        rg=y-Xg@cg
        seg=np.sqrt(np.diag(np.linalg.inv(Xg.T@Xg))*np.sum(rg**2)/(128-4))
        print("group contrast coef",cg[1:],"errors",seg[1:])
