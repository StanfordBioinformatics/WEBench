# WHY: Infer input moment structure algebraically from supplied conv1 and BN
# arrays. These are weight-only quadratic equations, not network evaluations.
import numpy as np
from scipy.linalg import hadamard
F = np.asarray(W["conv1_w"]).reshape(96,12)
v = np.asarray(W["bn1_var"])
m = np.asarray(W["bn1_mean"])
np.savez("/work/source.npz", **{k: np.asarray(x) for k,x in W.items() if k!="cam_resp"})
np.save("/work/cam_resp.npy", np.asarray(W["cam_resp"]))

mu_full = np.linalg.lstsq(F,m,rcond=None)[0]
T = np.kron(np.eye(3), np.ones((4,1)))
mu_color = np.linalg.lstsq(F@T,m,rcond=None)[0]
print("mean RGB standardized",mu_color, "raw",0.5+0.25*mu_color)
print("full cell means",mu_full.reshape(3,2,2))
print("mean equation relative residual full / constant-color",
      np.linalg.norm(F@mu_full-m)/np.linalg.norm(m),
      np.linalg.norm(F@T@mu_color-m)/np.linalg.norm(m))

# Symmetric colour bases and spatial covariance bases.
colors=[]
for c in range(3):
    for d in range(c,3):
        B=np.zeros((3,3)); B[c,d]=B[d,c]=1.
        colors.append(B)
I=np.eye(4)
H=np.zeros((4,4)); V=H.copy(); D=H.copy()
for i in range(4):
    for j in range(4):
        if i==j: continue
        a,b=divmod(i,2); c,d=divmod(j,2)
        if a==c: H[i,j]=1
        elif b==d: V[i,j]=1
        else: D[i,j]=1

models={}
for name,spatial in [
    ("isotropic",[I,H+V,D]),
    ("stationary",[I,H,V,D])]:
    bases=np.array([np.kron(C,S) for S in spatial for C in colors])
    X=np.einsum("oi,kij,oj->ok",F,bases,F)
    for weighting in ["absolute","relative"]:
        wt=np.ones(96) if weighting=="absolute" else 1/np.maximum(v,0.015)
        theta=np.linalg.lstsq(X*wt[:,None],v*wt,rcond=None)[0]
        cov=np.einsum("k,kij->ij",theta,bases)
        pred=np.einsum("oi,ij,oj->o",F,cov,F)
        ev=np.linalg.eigvalsh(cov)
        label=name+"_"+weighting
        models[label]=cov
        print("\n",label,"eig",np.round(ev,6))
        print("variance eq RMS relative",np.sqrt(np.mean(((pred-v)/v)**2)),
              "absolute",np.sqrt(np.mean((pred-v)**2)))
        print("same-site RGB covariance\n",cov[np.ix_([0,4,8],[0,4,8])])
        print("adjacent pixel difference covariance\n",
              2*(cov[np.ix_([0,4,8],[0,4,8])]-cov[np.ix_([0,4,8],[1,5,9])]))
# Unrestricted covariance for diagnosis only.
bases=[]
for i in range(12):
    for j in range(i,12):
        B=np.zeros((12,12)); B[i,j]=B[j,i]=1
        bases.append(B)
bases=np.array(bases)
X=np.einsum("oi,kij,oj->ok",F,bases,F)
theta=np.linalg.lstsq(X,v,rcond=None)[0]
S=np.einsum("k,kij->ij",theta,bases)
print("\nunrestricted covariance eigenvalues",np.linalg.eigvalsh(S))
print("unrestricted absolute residual RMS",np.sqrt(np.mean((X@theta-v)**2)))
np.savez("/work/moments.npz",mu=np.tile(mu_color[:,None],(1,4)).ravel(), **models)
