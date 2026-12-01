# WHY: Improve filter-operator reconstruction using weights only, never outputs or activations.
import numpy as np
from scipy.optimize import minimize
D=np.load("/work/intermediate.npz")
lab=D["conv6_labels"]
C=np.concatenate([W[s+"_conv6_w"].reshape(128,-1) for s in ("A","B")])
b=np.r_[W["A_conv6_b"],W["B_conv6_b"]]
NC=D["conv6_w"].reshape(128,-1); nb=D["conv6_b"]
mu=np.load("/work/weight_center.npy")
c5=W["base_conv5_w"].reshape(128,-1)
P=np.einsum("oih,ij->ohj",C.reshape(256,128,7),c5).reshape(256,-1)
PN=np.einsum("oih,ij->ohj",NC.reshape(128,128,7),c5).reshape(128,-1)
scale=np.linalg.norm(C)/np.linalg.norm(P)
P=np.c_[P*scale,C@np.repeat(mu,7)+b]
PN=np.c_[PN*scale,NC@np.repeat(mu,7)+nb]
R=np.zeros((256,128));R[np.arange(256),lab]=1
T=R.copy()
sizes=np.bincount(lab)
cos=(P/np.linalg.norm(P,axis=1)[:,None])@(PN/np.linalg.norm(PN,axis=1)[:,None]).T
reg=.05*np.median(np.sum(P*P,axis=1))
for i in range(256):
    own=lab[i]
    if sizes[own]==1:
        continue
    eligible=np.flatnonzero((sizes>1)&(cos[i]>=max(.9,cos[i,own]-.03)))
    eligible=np.unique(np.r_[own,eligible[np.argsort(cos[i,eligible])[-11:]]])
    V=PN[eligible]
    prior=(eligible==own).astype(float)
    H=V@V.T+reg*np.eye(len(eligible))
    q=V@P[i]+reg*prior
    fit=minimize(lambda a: .5*a@H@a-q@a,prior,
                 jac=lambda a:H@a-q,bounds=[(0,1)]*len(eligible),
                 constraints={"type":"eq","fun":lambda a:a.sum()-1,
                              "jac":lambda a:np.ones_like(a)},
                 method="SLSQP",options={"ftol":1e-12,"maxiter":150})
    if not fit.success:
        raise RuntimeError(fit.message)
    T[i]=0;T[i,eligible]=fit.x
Ffull=np.zeros((256,256))
Ffull[:128,:128]=W["A_fc1_w"];Ffull[128:,128:]=W["B_fc1_w"]
out={k:D[k].copy() for k in D.files}
out["fc1_w"]=Ffull@T
out["reconstruction"]=T
np.savez("/work/intermediate_refined.npz",**out)
print("Weight-operator residual, hard quotient:",np.linalg.norm(P-R@PN))
print("Weight-operator residual, convex quotient:",np.linalg.norm(P-T@PN))
print("Mean own-cluster coefficient",T[np.arange(256),lab].mean(),
      "minimum",T[np.arange(256),lab].min())
print("Maximum simplex error",np.max(np.abs(T.sum(axis=1)-1)))
