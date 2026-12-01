# WHY: Optimize only a weight-Gram objective in the known six-dimensional corruption subspace.
import numpy as np
from scipy.optimize import minimize
D=np.load("/work/head_source.npz"); P=np.load("/work/output_provisional.npz")
T=np.load("/work/gram_trajectory.npz")
A,b,C,d=[D[k] for k in ("A","b","C","d")]; R=P["R"]
missing=[2,3,4,7,8,9]
Q=np.asarray(W["mislabel_matrix"]).T-np.eye(12)
U=np.linalg.qr(R.T@Q[:,missing],mode="reduced")[0]
Vobs=U.T@A
Ares=A-U@Vobs
Ft=np.asarray(W["conv6_w"])
off=np.triu_indices(128,1)
def target_from(F):
    F=F.reshape(128,-1)
    K=F@F.T; K/=np.sqrt(np.outer(np.diag(K),np.diag(K)))
    t=K[off].copy(); t-=t.mean();t/=np.linalg.norm(t)
    return t
target=target_from(Ft)
target_sum=target_from(Ft.sum(axis=(2,3)))
target_even=target_from(Ft[:,:,::2,:])
target_odd=target_from(Ft[:,:,1::2,:])
def scoregrad(Z,t):
    G=Z.T@Z; diag=np.diag(G); denom=np.sqrt(np.outer(diag,diag))
    H=G/denom
    v=H[off].copy();v-=v.mean();n=np.linalg.norm(v);vn=v/n
    score=vn@t
    dv=(t-score*vn)/n;dv-=dv.mean()
    E=np.zeros_like(G);E[off]=dv/2;E+=E.T
    J=E/denom
    J[np.diag_indices(128)]-=np.sum(E*H,axis=1)/diag
    return float(score),2*Z@J
def optimize(lam,t):
    def fun(flat):
        V=flat.reshape(6,128);delta=V-Vobs
        Z=Ares+U@V
        sc,grad=scoregrad(Z,t)
        return -sc+lam*np.sum(delta**2),(-U.T@grad+2*lam*delta).ravel()
    opt=minimize(fun,Vobs.ravel(),jac=True,method="L-BFGS-B",
                 options={"maxiter":250,"ftol":1e-12,"gtol":1e-8})
    return Ares+U@opt.x.reshape(6,128), opt
print("Source full/sum/even/odd",*[scoregrad(A,t)[0] for t in [target,target_sum,target_even,target_odd]])
print("Trajectory full/sum/even/odd",*[scoregrad(T["A_proposed"],t)[0] for t in [target,target_sum,target_even,target_odd]])
saved={"U":U}
for lam in [.02,.01,.005,.002,.001]:
    Z,opt=optimize(lam,target)
    print("lambda",lam,"edit norm",np.linalg.norm(Z-A),"full/sum/even/odd",
          *[round(scoregrad(Z,t)[0],6) for t in [target,target_sum,target_even,target_odd]],
          "converged",opt.success)
    print("  singular values",np.linalg.svd(Z,compute_uv=False)[:10])
    saved["A_lam_"+str(lam)]=Z
# A weight-coordinate split checks whether the alignment transfers across convolution kernel entries.
for lam in [.01,.005,.002]:
    Z,opt=optimize(lam,target_even)
    print("even-fit",lam,"edit norm",np.linalg.norm(Z-A),
          "even/odd",scoregrad(Z,target_even)[0],scoregrad(Z,target_odd)[0])
np.savez("/work/gram_refinement.npz",**saved)
