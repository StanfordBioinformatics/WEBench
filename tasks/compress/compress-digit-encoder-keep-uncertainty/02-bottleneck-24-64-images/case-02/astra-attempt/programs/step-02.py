# WHY: Construct rank-24 candidates by minimizing stated quadratic weight-matrix errors.
# Only weights and the calibration mean/covariance enter these decompositions.
import numpy as np, json
from pathlib import Path
z=np.load("/work/source_arrays.npz")
A=z["W"]; X=z["X_cal"]; M=z["M"]; L=z["L"]
m=X.mean(axis=0)
cov=(X-m).T@(X-m)/len(X)
print("M row norms",np.linalg.norm(M,axis=1))
print("L row norms",np.linalg.norm(L,axis=1))
specs=[
 ("c0",.20,"identity",0.,1.,False),
 ("c1",.20,"heads",0.,1.,False),
 ("c2",.20,"heads",.50,1.,False),
 ("c3",.20,"heads",.80,1.,False),
 ("c4",.20,"heads",.95,1.,False),
 ("c5",.05,"heads",.80,1.,False),
 ("c6",.50,"heads",.80,1.,False),
 ("c7",.20,"heads",.80,1.,True),
 ("c8",.20,"heads",.50,.25,False),
 ("c9",.20,"heads",.80,.25,False),
]
manifest=[]
for name,shrink,kind,t,lscale,keepmean in specs:
    C=(1-shrink)*cov+shrink*np.diag(np.diag(cov))+np.outer(m,m)
    # Small weight-norm regularizer also covers pixels constant in calibration.
    C+=1e-4*np.eye(64)
    ce,cq=np.linalg.eigh(C)
    root=(cq*np.sqrt(ce))@cq.T
    invroot=(cq/np.sqrt(ce))@cq.T
    S=M.T@M+(8/np.exp(2))*lscale**2*(L.T@L)
    H=np.eye(128) if kind=="identity" else (t*S+(1-t)*np.diag(np.diag(S))+1e-8*np.eye(128))
    B=root@A.T@H@A@root
    if keepmean:
        q=invroot@m; q=q/np.linalg.norm(q)
        P=np.eye(64)-np.outer(q,q)
        ev,E=np.linalg.eigh(P@B@P)
        Q=np.column_stack((q,E[:,-23:]))
        Q=np.linalg.qr(Q)[0]
    else:
        ev,E=np.linalg.eigh(B)
        Q=E[:,-24:]
    U=A@root@Q
    V=Q.T@invroot
    # Rebalance the factors without changing their product.
    uu,ss,vv=np.linalg.svd(U,full_matrices=False)
    U=uu*np.sqrt(ss)
    V=(np.sqrt(ss)[:,None]*vv)@V
    path=f"/work/{name}.npz"
    np.savez(path,U=U.astype(np.float64),V=V.astype(np.float64))
    E=A-U@V
    weighted=float(np.trace(H@E@C@E.T)/np.trace(H@A@C@A.T))
    calmetric=float(np.trace(E@(cov+np.outer(m,m))@E.T))
    meanerr=float(np.linalg.norm(E@m))
    print(name,"weight-objective residual fraction",weighted,
          "unweighted moment error",calmetric,"mean-direction error",meanerr)
    manifest.append(dict(name=name,path=path,shrink=shrink,metric=kind,t=t,lscale=lscale,keepmean=keepmean))
Path("/work/candidates.json").write_text(json.dumps(manifest,indent=2))
np.save("/work/cal.npy",X)
for i in range(0,64,16):
    np.save(f"/work/cal_{i:02d}.npy",X[i:i+16])
# A valid provisional answer exists before any execution measurements.
u=np.load("/work/c3.npz")
np.savez("/work/answer.npz",U=u["U"],V=u["V"])
