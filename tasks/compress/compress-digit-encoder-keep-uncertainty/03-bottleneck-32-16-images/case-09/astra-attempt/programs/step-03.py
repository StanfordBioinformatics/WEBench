# WHY: Construct rank-32 candidates by closed-form, weight-level quadratic approximation.
import numpy as np, json
from pathlib import Path
A=np.load("/work/source_arrays.npz")
S=np.load("/work/input_summary.npz")
w,m,l=A["W"],A["M"],A["L"]
mean,cov=S["mean"],S["cov"]
var=np.diag(cov).reshape(8,8)
vp=np.pad(var,((1,1),(0,0)),mode="edge")
smooth=(vp[:-2]+2*vp[1:-1]+vp[2:])/4
v=np.maximum((.85*var+.15*smooth).ravel(),.001)
coords=np.array([(r,c) for r in range(8) for c in range(8)])
dist=((coords[:,None]-coords[None,:])**2).sum(axis=2)
def root(mat, inverse=False):
    vals,vecs=np.linalg.eigh(mat)
    vals=np.maximum(vals, max(vals.max()*1e-12,1e-14))
    return (vecs*(vals**(-.5 if inverse else .5)))@vecs.T
def make_cov(eta,ell):
    corr=np.eye(64) if ell==0 else np.exp(-dist/(2*ell**2))
    prior=np.sqrt(v[:,None]*v[None,:])*corr
    return np.outer(mean,mean)+eta*cov+(1-eta)*prior
def make_metric(kind,gamma=1.):
    q=m.T@m+gamma*(l.T@l)
    if kind=="identity": return np.eye(128)
    if kind=="diag": return np.diag(np.diag(q))
    rho={"mix50":.5,"mix80":.8}[kind]
    return rho*q+(1-rho)*np.diag(np.diag(q))
manifest=[]
def build(name,C,R,desc):
    cr,ci=root(C),root(C,True)
    rr,ri=root(R),root(R,True)
    left,s,right=np.linalg.svd(rr@w@cr,full_matrices=False)
    U=(ri@left[:,:32])*np.sqrt(s[:32])
    V=(np.sqrt(s[:32])[:,None]*right[:32])@ci
    path=f"/work/{name}.npz"
    np.savez(path,U=U.astype(np.float64),V=V.astype(np.float64))
    manifest.append(dict(name=name,file=path,**desc,
                         relative_weight_error=float(np.sqrt(np.sum(s[32:]**2)/np.sum(s*s))),
                         weighted_residual=float(np.sum(s[32:]**2))))
for eta in [.25,.60]:
    for ell in [0.,.70,1.0]:
        for kind in ["identity","diag","mix50","mix80"]:
            name=f"c_e{int(100*eta):02d}_s{int(100*ell):03d}_{kind}"
            build(name,make_cov(eta,ell),make_metric(kind),
                  dict(eta=eta,ell=ell,metric=kind,gamma=1.))
for gamma in [.1,4.]:
    for kind in ["mix50","mix80"]:
        name=f"c_extra_g{gamma}_{kind}"
        build(name,make_cov(.4,.7),make_metric(kind,gamma),
              dict(eta=.4,ell=.7,metric=kind,gamma=gamma))
build("c_plain_svd",np.eye(64),np.eye(128),
      dict(eta=None,ell=None,metric="identity",gamma=None))
Path("/work/candidates.json").write_text(json.dumps(manifest,indent=2))
print("Built",len(manifest),"fixed candidates.")
for z in manifest:
    print(z["name"],"relative quadratic error",round(z["relative_weight_error"],5))
