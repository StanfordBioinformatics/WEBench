# WHY: Build a fixed portfolio using only weight matrices and calibration mean/covariance.
import numpy as np
from scipy.linalg import null_space
from pathlib import Path
Z = np.load("/work/source_arrays.npz")
A, M, L = Z["W"], Z["M"], Z["L"]
X = Z["X_cal"]
m = X.mean(0)
C0 = (X-m).T@(X-m)/len(X)
v = .8*np.diag(C0) + .2*m*(1-m) + 1e-4
coords = np.array([(i//8,i%8) for i in range(64)])
dist2 = ((coords[:,None]-coords[None,:])**2).sum(-1)
spatial_kernel = .8*np.exp(-dist2/(2*.85**2)) + .2*np.eye(64)
prior = np.sqrt(v[:,None]*v[None,:])*spatial_kernel
Cm = np.outer(m,m)
covs = {
    "column": Cm+np.diag(v),
    "spatial": Cm+prior,
    "mixed": Cm+.5*C0+.5*prior
}
H0 = M.T@M+(8/np.exp(2))*L.T@L
Hdiag = np.diag(np.diag(H0))
Hrandom = .25*(H0+Hdiag)
# A positive-semidefinite geometric metric from pairwise angles of weight rows.
rowgram = A@(.5*C0+.5*prior)@A.T
rownorm = np.sqrt(np.maximum(np.diag(rowgram),1e-30))
cosines = np.clip(rowgram/np.outer(rownorm,rownorm),-1,1)
angle_kernel = .25+np.arcsin(cosines)/(2*np.pi)
Hgeom = H0*angle_kernel
# Decoder geometry: average of all-on and diagonal weight Grams.
G2 = Z["D2"].T@Z["D2"]
Gz = .25*Z["D1"].T@(G2+np.diag(np.diag(G2)))@Z["D1"]
Gz *= 8/np.trace(Gz)
Hdecoder = (M.T@(np.eye(8)+Gz)@M+(8/np.exp(2))*L.T@L)*angle_kernel

def roots(B):
    e,q=np.linalg.eigh((B+B.T)/2)
    e=np.maximum(e, max(float(e.max()),1)*1e-12)
    return (q*np.sqrt(e))@q.T, (q/np.sqrt(e))@q.T

def weighted(A,C,H,r):
    H=H+np.eye(len(H))*max(np.trace(H)/len(H),1e-12)*1e-8
    hs,hi=roots(H)
    cs,ci=roots(C)
    p,s,qt=np.linalg.svd(hs@A@cs, full_matrices=False)
    U=(hi@p[:,:r])*np.sqrt(s[:r])
    V=np.sqrt(s[:r,None])*(qt[:r]@ci)
    return U,V

def mean_preserving(C,H):
    q=m/np.linalg.norm(m)
    Q=null_space(q[None,:])
    U,V=weighted(A@Q,Q.T@C@Q,H,31)
    return np.column_stack((A@q,U)), np.vstack((q,V@Q.T))

designs=[
    ("svd",np.eye(64),np.eye(128),False),
    ("moment",covs["mixed"],np.eye(128),False),
    ("diagonal",covs["mixed"],Hdiag,False),
    ("column",covs["column"],Hrandom,False),
    ("spatial",covs["spatial"],Hrandom,False),
    ("mixed",covs["mixed"],Hrandom,False),
    ("geometry",covs["mixed"],Hgeom,False),
    ("mean_exact",covs["mixed"],Hgeom,True),
    ("decoder",covs["mixed"],Hdecoder,True),
    ("linear_priority",covs["mixed"],Hgeom+H0,True),
]
for name,C,H,exact in designs:
    U,V=mean_preserving(C,H) if exact else weighted(A,C,H,32)
    # Balance each factor column/row without changing their product.
    scale=np.sqrt(np.linalg.norm(V,axis=1)/np.maximum(np.linalg.norm(U,axis=0),1e-30))
    U=U*scale
    V=V/scale[:,None]
    np.savez("/work/"+name+".npz",U=U.astype(np.float64),V=V.astype(np.float64))
    E=A-U@V
    print(name, "weight error",round(float(np.linalg.norm(E)),5),
          "moment-weighted error",round(float(np.trace(E@covs["mixed"]@E.T)),5),
          "linear head error",round(float(np.trace(H0@E@covs["mixed"]@E.T)),5),
          "mean-direction error",round(float(np.linalg.norm(E@m)),7))
np.savez("/work/design_moments.npz",mean=m,cov=C0,prior=prior,H0=H0,Hgeom=Hgeom)
Path("/work/candidate_names.txt").write_text("\n".join(d[0] for d in designs))
print("All ten designs saved before behavioral evaluation.")
