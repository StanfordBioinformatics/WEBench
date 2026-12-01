# WHY: Construct fixed, analytically specified rank-24 candidates from weights and
# calibration mean/covariance only, before observing any network behavior.
import numpy as np, json
from pathlib import Path
Z=np.load("/work/source_arrays.npz")
S=np.load("/work/input_statistics.npz")
A=Z["W"]; M=Z["M"]; L=Z["L"]; m=S["mean"]; C0=S["cov"]
r=24
C=np.outer(m,m)+.85*C0+.15*np.diag(np.diag(C0))
C+=1e-4*np.trace(C0)/64*np.eye(64)
def roots(B):
    e,Q=np.linalg.eigh((B+B.T)/2)
    assert e.min()>0
    return (Q*np.sqrt(e))@Q.T,(Q*(1/np.sqrt(e)))@Q.T
Cs,Ci=roots(C)
T=np.vstack([M,L])
G=T.T@T
dg=np.diag(G)
I=np.eye(128)
metrics={
    "covariance":I,
    "row_sensitivity":np.diag(dg),
    "coherent":G+np.diag(dg),
    "gate_bound":np.diag(np.sum(np.abs(G),axis=1))
}
names=[]
for name,H in metrics.items():
    Hs,Hi=roots(H)
    B=Hs@A@Cs
    if name=="covariance":
        Q=np.linalg.svd(B,full_matrices=False)[0][:,:r]
    else:
        p=Hs@(A@m)
        p=p/np.linalg.norm(p)
        Bperp=B-np.outer(p,p@B)
        Qr=np.linalg.svd(Bperp,full_matrices=False)[0][:,:r-1]
        Q=np.column_stack([p,Qr])
        Q=np.linalg.qr(Q)[0]
    U=Hi@Q
    V=Q.T@Hs@A
    # Balance factors while retaining exactly the same product.
    su=np.linalg.norm(U,axis=0); sv=np.linalg.norm(V,axis=1)
    scale=np.sqrt(sv/su)
    U=U*scale; V=V/scale[:,None]
    file=f"/work/{name}.npz"
    np.savez(file,U=U.astype(np.float64),V=V.astype(np.float64))
    names.append(name)
    E=A-U@V
    print(name, "weighted residual",float(np.trace(H@E@C@E.T)),
          "preactivation second-moment residual",float(np.trace(E@C@E.T)),
          "mean-map residual",float(np.linalg.norm(E@m)),
          "unmasked-head residual",float(np.linalg.norm(T@E@Cs)))
# Exact linear-head and mean preservation, with seven remaining directions
# minimizing the row-sensitivity-weighted matrix residual.
Hs,Hi=roots(metrics["row_sensitivity"])
B=Hs@A@Cs
constraint_rows=np.vstack([T@A@Cs,(Ci@m)[None,:]])
_,sv,Vh=np.linalg.svd(constraint_rows,full_matrices=False)
nc=int(np.sum(sv>sv[0]*1e-10))
Q0=Vh[:nc].T
Bres=B-(B@Q0)@Q0.T
Qr=np.linalg.svd(Bres,full_matrices=False)[2][:r-nc].T
Q=np.linalg.qr(np.column_stack([Q0,Qr]))[0]
U=A@Cs@Q
V=Q.T@Ci
su=np.linalg.norm(U,axis=0); ss=np.linalg.norm(V,axis=1)
scale=np.sqrt(ss/su)
U=U*scale; V=V/scale[:,None]
np.savez("/work/head_exact.npz",U=U.astype(np.float64),V=V.astype(np.float64))
names.append("head_exact")
E=A-U@V
print("head_exact","constraints",nc,
      "preactivation second-moment residual",float(np.trace(E@C@E.T)),
      "mean-map residual",float(np.linalg.norm(E@m)),
      "unmasked-head residual",float(np.linalg.norm(T@E@Cs)))
json.dump({"names":names,"rank":24,"covariance_shrinkage":0.15},
          open("/work/designs.json","w"),indent=2)
# Prepare the supplied inputs for EXECUTE. No network is evaluated here.
X=Z["X_cal"]
for j in range(4):
    np.save(f"/work/cal{j}.npy",X[16*j:16*j+16])
print("Candidates:",names)
