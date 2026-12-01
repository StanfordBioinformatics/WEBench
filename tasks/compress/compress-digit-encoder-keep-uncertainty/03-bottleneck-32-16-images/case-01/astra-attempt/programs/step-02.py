# WHY: Construct a fixed suite of analytic rank-32 compressions from weights and
# calibration mean/covariance, without evaluating any network on an input.
import numpy as np, scipy.linalg as la, json
A = np.load("/work/source_arrays.npz")
W0, b, M, L = (A[k] for k in ("W","b","M","L"))
X = A["X_cal"]
n = len(X)
mean = X.mean(axis=0)
xc = X - mean
cov = xc.T @ xc / (n-1)
var = np.diag(cov) + 0.001
coords = np.stack(np.unravel_index(np.arange(64), (8,8)), axis=1)
dist2 = ((coords[:,None,:]-coords[None,:,:])**2).sum(axis=2)
spatial = np.exp(-dist2/(2*0.8**2))
prior_diag = np.diag(var)
prior_smooth = np.sqrt(var[:,None]*var[None,:]) * spatial
second = np.outer(mean,mean)
Cs = {
    "identity": np.eye(64),
    "diagonal": second + prior_diag,
    "shrink_diag": second + 0.5*cov + 0.5*prior_diag,
    "shrink_smooth": second + 0.5*cov + 0.5*prior_smooth,
    "smooth_prior": second + prior_smooth,
}
Q = M.T@M + L.T@L
qd = np.diag(Q)
def roots(T):
    val, vec = la.eigh((T+T.T)/2)
    val = np.maximum(val, max(val.max()*1e-12, 1e-14))
    return (vec*np.sqrt(val))@vec.T, (vec/np.sqrt(val))@vec.T

manifest = []
for cname, C in Cs.items():
    Cr, Ci = roots(C)
    if cname == "identity":
        gram = W0@W0.T + np.outer(b,b)
    else:
        wm = W0@mean
        gram = W0@C@W0.T + np.outer(wm,b) + np.outer(b,wm) + np.outer(b,b)
    sd = np.sqrt(np.maximum(np.diag(gram), 1e-20))
    cosine = np.clip(gram/(sd[:,None]*sd[None,:]), -1, 1)
    angular = 0.25 + np.arcsin(cosine)/(2*np.pi)
    metrics = {
        "plain": np.eye(128),
        "head_independent": Q + np.diag(qd),
        "head_angular": Q*angular + 0.02*np.diag(qd),
    }
    for hname, H in metrics.items():
        H = H * (128/np.trace(H))
        Hr, Hi = roots(H)
        target = Hr@W0@Cr
        uu, ss, vv = la.svd(target, full_matrices=False)
        U = (Hi@uu[:,:32])*np.sqrt(ss[:32])
        V = np.sqrt(ss[:32,None])*(vv[:32]@Ci)
        name = cname+"__"+hname
        path = "/work/"+name+".npz"
        np.savez(path, U=np.asarray(U,dtype=np.float64), V=np.asarray(V,dtype=np.float64))
        record = dict(name=name, path=path, covariance=cname, metric=hname,
                      relative_weight_objective=float(np.sum(ss[32:]**2)/np.sum(ss**2)),
                      largest_entry=float(max(np.abs(U).max(),np.abs(V).max())))
        manifest.append(record)
        print(name, "weighted residual", round(record["relative_weight_objective"],7),
              "max entry", round(record["largest_entry"],4))
with open("/work/manifest.json","w") as f:
    json.dump(manifest,f,indent=2)
np.save("/work/cal.npy", X)
np.savez("/work/input_moments.npz", mean=mean, covariance=cov, **Cs)
print("Saved",len(manifest),"candidates and /work/cal.npy")
