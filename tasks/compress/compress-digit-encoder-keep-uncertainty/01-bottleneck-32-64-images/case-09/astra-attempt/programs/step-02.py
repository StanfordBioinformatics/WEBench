# WHY: Construct a fixed candidate bank using only weights and calibration mean/covariance; no network outputs or activations are computed.
import numpy as np, json
from pathlib import Path
z=np.load("/work/source_arrays.npz")
w,m,l=z["W"],z["M"],z["L"]
x=z["X_cal"]
mean=x.mean(axis=0)
cov=(x-mean).T@(x-mean)/len(x)
moment=cov+np.outer(mean,mean)
# Small ridge handles unobserved/constant pixel directions.
ridge=1e-5
C0=moment+ridge*np.eye(64)
# Marginal-covariance shrinkage reduces uncertainty from only 64 observations.
Cs=.85*cov+.15*np.diag(np.diag(cov))+np.outer(mean,mean)+ridge*np.eye(64)
G=m.T@m+l.T@l
diagG=np.diag(np.diag(G))
metrics={
    "plain": np.eye(128),
    "diag": diagG,
    # Balance rowwise errors with preservation of head-projected weight products.
    "joint": .5*diagG+.5*G,
}
# An additional weight-alignment metric, PSD by the Schur product theorem.
wn=w/np.linalg.norm(w,axis=1,keepdims=True)
align=wn@wn.T
metrics["aligned"]=.25*diagG+.5*G+.25*(G*align)
def roots(A):
    v,Q=np.linalg.eigh((A+A.T)/2)
    v=np.maximum(v,1e-12)
    return (Q*np.sqrt(v))@Q.T,(Q*(1/np.sqrt(v)))@Q.T
bank=[]
for cname,C in [("emp",C0),("shr",Cs)]:
    cr,ci=roots(C)
    for hname,H in metrics.items():
        hr,hi=roots(H)
        p,s,qt=np.linalg.svd(hr@w@cr,full_matrices=False)
        U=hi@p[:,:32]*np.sqrt(s[:32])
        V=(np.sqrt(s[:32])[:,None]*qt[:32])@ci
        name=f"{cname}_{hname}"
        path=f"/work/{name}.npz"
        np.savez(path,U=U.astype(np.float64),V=V.astype(np.float64))
        E=w-U@V
        bank.append({"name":name,"path":path,"covariance":cname,"metric":hname})
        print(name,"weighted tail",float(np.sum(s[32:]**2)),
              "empirical preactivation weight error",float(np.trace(E@moment@E.T)),
              "unweighted residual norm",float(np.linalg.norm(E)),
              "max factor",float(max(np.max(abs(U)),np.max(abs(V)))))
Path("/work/candidate_bank.json").write_text(json.dumps(bank,indent=2))
for j in range(4):
    np.save(f"/work/cal{j}.npy",x[j*16:(j+1)*16])
# Separate 8-row files permit a paired source/candidate call if useful.
for j in range(8):
    np.save(f"/work/cal8_{j}.npy",x[j*8:(j+1)*8])
print("Candidate bank fixed:",[b["name"] for b in bank])
