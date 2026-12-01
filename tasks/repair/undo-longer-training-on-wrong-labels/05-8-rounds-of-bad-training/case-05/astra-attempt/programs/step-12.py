# WHY: Construct a sign-constrained reverse-trajectory edit using only weight statistics and frozen weight-Gram alignment.
import numpy as np
from scipy.optimize import minimize
D=np.load("/work/head_source.npz"); P=np.load("/work/output_provisional.npz")
T=np.load("/work/gram_trajectory.npz"); H=np.load("/work/common_drift.npz")
A,b,C,d=[D[k] for k in ("A","b","C","d")];R=P["R"]
Q=np.asarray(W["mislabel_matrix"]).T-np.eye(12)
missing=[2,3,4,7,8,9];J=R.T@Q[:,missing]
tau=.9*float(H["tau"])
off=np.triu_indices(128,1)
Ft=np.asarray(W["conv6_w"])
def target_from(F):
    F=F.reshape(128,-1);K=F@F.T
    K/=np.sqrt(np.outer(np.diag(K),np.diag(K)))
    t=K[off].copy();t-=t.mean();t/=np.linalg.norm(t);return t
targets=[target_from(Ft),target_from(Ft.sum(axis=(2,3))),
         target_from(Ft[:,:,::2,:]),target_from(Ft[:,:,1::2,:])]
def scoregrad(Z,t):
    G=Z.T@Z;di=np.diag(G);den=np.sqrt(np.outer(di,di));K=G/den
    v=K[off].copy();v-=v.mean();n=np.linalg.norm(v);vn=v/n;sc=vn@t
    dv=(t-sc*vn)/n;dv-=dv.mean()
    E=np.zeros_like(G);E[off]=dv/2;E+=E.T
    Dg=E/den;Dg[np.diag_indices(128)]-=np.sum(E*K,axis=1)/di
    return float(sc),2*Z@Dg
def soft(z):
    z=z-z.max(1,keepdims=True);p=np.exp(z);return p/p.sum(1,keepdims=True)
def optimize(lam):
    def fun(flat):
        p=soft(flat.reshape(6,128));X=tau*128*p
        delta=-J@X;Z=A+delta
        sc,grad=scoregrad(Z,targets[0])
        gx=J.T@grad+2*lam*(J.T@(J@X))
        gz=X*(gx-(gx*p).sum(1,keepdims=True))
        return -sc+lam*np.sum(delta**2),gz.ravel()
    opt=minimize(fun,np.zeros(6*128),jac=True,method="L-BFGS-B",
                 options={"maxiter":700,"ftol":1e-12,"gtol":1e-8,"maxcor":20})
    X=tau*128*soft(opt.x.reshape(6,128))
    return A-J@X,X,opt
print("Fixed reversed coefficient mean",tau)
saved={"J":J,"tau":tau}
for lam in [.02,.01,.005,.002]:
    Z,X,opt=optimize(lam)
    print("lambda",lam,"converged",opt.success,"iterations",opt.nit,
          "edit norm",np.linalg.norm(Z-A),"head norm",np.linalg.norm(Z))
    print("  full/sum/even/odd",*[round(scoregrad(Z,t)[0],6) for t in targets])
    print("  reverse-coefficient quantiles",np.quantile(X,[0,.25,.5,.75,.9,.99,1]))
    print("  first-layer singular values",np.linalg.svd(Z,compute_uv=False)[:10])
    saved["A_lam_"+str(lam)]=Z;saved["X_lam_"+str(lam)]=X
np.savez("/work/constrained_trajectory.npz",**saved)
