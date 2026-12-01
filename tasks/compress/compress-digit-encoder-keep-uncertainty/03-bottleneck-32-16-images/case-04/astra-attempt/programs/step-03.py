# WHY: Construct predetermined rank-32 weight approximations using only weights and input moments.
import numpy as np, json
from pathlib import Path
A = np.load("/work/source_arrays.npz")
W0,M,L = A["W"],A["M"],A["L"]
X=A["X_cal"]; m=X.mean(0); C=(X-m).T@(X-m)/len(X)
Path("/work/candidates").mkdir(exist_ok=True)

def roots(A):
    e,Q=np.linalg.eigh(A)
    e=np.maximum(e,1e-12)
    return (Q*np.sqrt(e))@Q.T,(Q/np.sqrt(e))@Q.T

def build(name, rho=.25, alpha=1., lc=.5, floor=.0002, meanweight=1., mode="heads"):
    if mode=="plain":
        H=np.eye(128); S=np.eye(64)
    else:
        v=.5*np.diag(C)+.325*m*(1-m)+floor
        S=meanweight*np.outer(m,m)+rho*C+(1-rho)*np.diag(v)
        if mode=="input":
            H=np.eye(128)
        else:
            G=M.T@M+lc*(L.T@L)
            H=G+alpha*np.diag(np.diag(G))
    hs,hi=roots(H); ss,si=roots(S)
    P,s,Q=np.linalg.svd(hs@W0@ss,full_matrices=False)
    U=(hi@P[:,:32])*np.sqrt(s[:32])
    V=np.sqrt(s[:32])[:,None]*(Q[:32]@si)
    path=f"/work/candidates/{name}.npz"
    np.savez(path,U=np.asarray(U,dtype=np.float64),V=np.asarray(V,dtype=np.float64))
    return dict(name=name,path=path,rho=rho,alpha=alpha,lc=lc,floor=floor,
                meanweight=meanweight,mode=mode,
                weighted_tail=float(np.sum(s[32:]**2)/np.sum(s**2)))

specs=[
    ("plain",dict(mode="plain")),
    ("input0",dict(mode="input",rho=0.)),
    ("input25",dict(mode="input")),
    ("h25_a1",dict()),
    ("h25_a025",dict(alpha=.25)),
    ("h25_a4",dict(alpha=4.)),
    ("h25_a01",dict(alpha=.1)),
    ("h25_l2",dict(lc=2.)),
    ("h25_l8",dict(lc=8.)),
    ("h0_a1",dict(rho=0.)),
    ("h0_a025",dict(rho=0.,alpha=.25)),
    ("h0_a4",dict(rho=0.,alpha=4.)),
    ("h50_a1",dict(rho=.5)),
    ("h50_a025",dict(rho=.5,alpha=.25)),
    ("h50_a4",dict(rho=.5,alpha=4.)),
    ("h75_a1",dict(rho=.75)),
    ("h75_a025",dict(rho=.75,alpha=.25)),
    ("h25_mean4",dict(meanweight=4.)),
    ("h25_floor2",dict(floor=.002)),
    ("h25_l2_a025",dict(lc=2.,alpha=.25)),
    ("h0_l2",dict(rho=0.,lc=2.)),
    ("h50_l2",dict(rho=.5,lc=2.)),
]
manifest=[build(name,**kw) for name,kw in specs]
with open("/work/candidates/manifest.json","w") as f: json.dump(manifest,f,indent=2)
for c in manifest: print(c["name"],"weighted squared tail",round(c["weighted_tail"],6))
