# WHY: Build a fixed family by minimizing weighted matrix-approximation errors.
# All objectives use weights, calibration mean/covariance, and a stated spatial prior.
import numpy as np, json
from pathlib import Path
s = np.load("/work/source_arrays.npz")
m = np.load("/work/moments.npz")
W0 = s["W"]
out = Path("/work/candidates")
out.mkdir(exist_ok=True)

mu = np.clip(0.75*m["mean"] + 0.25*m["cal_mean"], 0.001, 0.999)
v = mu*(1-mu)
mix = 0.75*m["second"] + 0.25*m["cal_second"]
coords = np.indices((8,8)).reshape(2,-1).T
dist2 = ((coords[:,None,:]-coords[None,:,:])**2).sum(axis=-1)
kernel = np.exp(-dist2/(2*0.85**2))
spatial_var = 0.65*v
spatial_cov = kernel * np.sqrt(np.outer(spatial_var, spatial_var))
mean_mix = 0.75*m["mean"] + 0.25*m["cal_mean"]

Cs = {
    "decoder": mix + 0.05*np.diag(v) + 1e-6*np.eye(64),
    "robust": mix + 0.30*np.diag(v) + 1e-6*np.eye(64),
    "spatial": np.outer(mean_mix,mean_mix) + 0.55*m["cov"] +
               0.35*spatial_cov + 0.15*m["cal_cov"] +
               0.08*np.diag(v) + 1e-6*np.eye(64),
}
Q = s["M"].T@s["M"] + s["L"].T@s["L"]
diag = np.diag(np.diag(Q))
Hs = {
    "uniform": np.eye(128),
    "diagonal": diag,
    "balanced": diag + Q,
    "linear": diag + 4*Q,
}

def roots(A):
    w, Z = np.linalg.eigh((A+A.T)/2)
    w = np.maximum(w, 1e-12)
    return (Z*np.sqrt(w))@Z.T, (Z/np.sqrt(w))@Z.T

def factor(C,H):
    Croot, Cinv = roots(C)
    Hroot, Hinv = roots(H)
    P,d,Qt = np.linalg.svd(Hroot@W0@Croot, full_matrices=False)
    U = (Hinv@P[:,:32])*np.sqrt(d[:32])
    V = np.sqrt(d[:32,None])*(Qt[:32]@Cinv)
    return U,V,float(np.sum(d[32:]**2)/np.sum(d**2))

manifest = []
for cn,C in Cs.items():
    for hn,H in Hs.items():
        name = cn+"_"+hn
        U,V,tail = factor(C,H)
        path = str(out/(name+".npz"))
        np.savez(path,U=U.astype(np.float64),V=V.astype(np.float64))
        manifest.append({"name":name,"file":path,"metric_tail_fraction":tail})
        print(name, "weighted tail fraction", round(tail,6),
              "max factor entry", round(max(abs(U).max(),abs(V).max()),3))

U,V,tail = factor(np.eye(64),np.eye(128))
path = str(out/"ordinary_svd.npz")
np.savez(path,U=U,V=V)
manifest.append({"name":"ordinary_svd","file":path,"metric_tail_fraction":tail})
with open("/work/design_manifest.json","w") as f:
    json.dump(manifest,f,indent=2)
np.savez("/work/design_metrics.npz", **{"C_"+k:v for k,v in Cs.items()},
         **{"H_"+k:v for k,v in Hs.items()})
print("Fixed", len(manifest), "candidates.")
