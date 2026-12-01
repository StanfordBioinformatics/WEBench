# WHY: Build fixed rank-24 candidates using only weight tensors and calibration mean/covariance.
# No per-image activations or outputs are computed.
import numpy as np
from scipy.special import ndtr
from pathlib import Path
import json

z=np.load("/work/source_arrays.npz")
stats=np.load("/work/statistics.npz")
W0=z["W"]; M=z["M"]; L=z["L"]; b=z["b"]
mean=stats["mean"]; cov=stats["cov"]
n=64; r=24

# Gaussian-moment proxy for row importance; this uses summary moments only,
# not ReLU evaluations on the calibration images or on their mean.
row_mean=W0@mean+b
row_var=np.einsum("ij,jk,ik->i",W0,cov,W0)
p=np.clip(ndtr(row_mean/np.sqrt(np.maximum(row_var,1e-12))),0.05,0.98)
print("Summary-derived mask probability quantiles:",np.quantile(p,[0,.1,.25,.5,.75,.9,1]))
print("Preactivation summary mean/std quantiles:",
      np.quantile(row_mean,[0,.25,.5,.75,1]),
      np.quantile(np.sqrt(row_var),[0,.25,.5,.75,1]))

def roots(A):
    vals,vec=np.linalg.eigh((A+A.T)/2)
    vals=np.maximum(vals,1e-12)
    return (vec*np.sqrt(vals))@vec.T, (vec/np.sqrt(vals))@vec.T

def make_metric(kind, lam=2.0):
    Q=M.T@M+lam*(L.T@L)
    dg=np.diag(np.diag(Q))
    if kind=="identity":
        G=np.eye(128)
    elif kind=="diagonal":
        G=dg
    elif kind=="half":
        G=.5*Q+.5*dg
    elif kind=="strong":
        G=.85*Q+.15*dg
    elif kind=="moment":
        G=(p[:,None]*Q)*p[None,:]+np.diag(p*(1-p)*np.diag(Q))
    elif kind=="moment_strong":
        G=(p[:,None]*Q)*p[None,:]+.35*np.diag(p*(1-p)*np.diag(Q))
    else:
        raise ValueError(kind)
    G=G/(np.trace(G)/128)
    # Uniform floor protects infrequently active rows.
    return .98*G+.02*np.eye(128)

def factor(G,S,preserve_mean):
    A,Ai=roots(G); C,Ci=roots(S)
    B=A@W0@C
    if preserve_mean:
        u=A@W0@mean
        u=u/np.linalg.norm(u)
        residual=B-np.outer(u,u@B)
        left,s,right=np.linalg.svd(residual,full_matrices=False)
        leftfactor=np.column_stack([u,left[:,:r-1]*s[:r-1]])
        rightfactor=np.vstack([u@B,right[:r-1]])@Ci
    else:
        left,s,right=np.linalg.svd(B,full_matrices=False)
        leftfactor=left[:,:r]*s[:r]
        rightfactor=right[:r]@Ci
    U=Ai@leftfactor
    V=rightfactor
    # Balance factor norms without changing their product.
    scale=np.sqrt(np.linalg.norm(V,axis=1)/np.maximum(np.linalg.norm(U,axis=0),1e-30))
    return U*scale,V/scale[:,None]

specs=[]
# All variants are specified before behavioral evaluation.
for shrink in [0.05,0.20,0.40]:
    for kind in ["identity","half","strong","moment","moment_strong"]:
        specs.append(dict(shrink=shrink,kind=kind,lam=2.0,preserve=False))
for shrink in [0.05,0.20,0.40]:
    for kind in ["moment","moment_strong"]:
        specs.append(dict(shrink=shrink,kind=kind,lam=2.0,preserve=True))
for lam in [.5,8.0]:
    for kind in ["moment","moment_strong"]:
        specs.append(dict(shrink=.20,kind=kind,lam=lam,preserve=True))
# A weight-only reference with no calibration covariance.
specs.append(dict(shrink=1.0,kind="identity",lam=2.0,preserve=False,isotropic=True))

manifest=[]
for i,spec in enumerate(specs):
    if spec.get("isotropic",False):
        S=np.eye(64)
    else:
        shrink=spec["shrink"]
        C=(1-shrink)*cov+shrink*np.diag(np.diag(cov))
        # Small isotropic floor handles unseen variation in nearly constant pixels.
        C=C+1e-4*np.eye(64)
        S=C+np.outer(mean,mean)
    G=make_metric(spec["kind"],spec["lam"])
    U,V=factor(G,S,spec["preserve"])
    path=f"/work/candidate_{i:02d}.npz"
    np.savez(path,U=np.asarray(U,dtype=np.float64),V=np.asarray(V,dtype=np.float64))
    err=W0-U@V
    weighted_error=np.trace(G@err@S@err.T)
    item=dict(id=i,path=path,**spec,weight_objective=float(weighted_error))
    manifest.append(item)
    print(item)

Path("/work/manifest.json").write_text(json.dumps(manifest,indent=2))
# Predetermined, interleaved calibration batches for EXECUTE only.
rng=np.random.default_rng(718)
order=rng.permutation(64)
np.save("/work/calibration_order.npy",order)
for start in range(0,64,8):
    np.save(f"/work/cal_{start:02d}_{start+8:02d}.npy",z["X_cal"][order[start:start+8]])
for start in range(0,64,16):
    np.save(f"/work/cal_{start:02d}_{start+16:02d}.npy",z["X_cal"][order[start:start+16]])
