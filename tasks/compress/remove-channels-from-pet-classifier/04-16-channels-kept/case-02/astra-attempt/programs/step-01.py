# WHY: Inspect weight structure and spectra to identify an algebraic compression of layer 6.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print(type(W))
print(list(W.keys()))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W.keys()})
for l in range(1,7):
    a = np.asarray(W[f"conv{l}_w"], dtype=np.float64)
    gam = np.asarray(W[f"bn{l}_gamma"], dtype=np.float64)
    var = np.asarray(W[f"bn{l}_var"], dtype=np.float64)
    fac = gam / np.sqrt(var + 1e-5)
    f = (a * fac[:,None,None,None]).reshape(a.shape[0], -1)
    b = fac*(W[f"conv{l}_b"]-W[f"bn{l}_mean"])+W[f"bn{l}_beta"]
    s = np.linalg.svd(f, compute_uv=False)
    print("layer", l, "norm", np.linalg.norm(f), "bias range", (b.min(), b.max()),
          "sv", np.round(s[:24],4), "tail", np.round(s[-8:],6))
    if l == 6:
        norm = np.linalg.norm(f, axis=1)
        sim = (f @ f.T)/(norm[:,None]*norm[None,:])
        np.fill_diagonal(sim, -np.inf)
        print("nearest filter cosine quantiles", np.quantile(sim.max(1), [0,.1,.25,.5,.75,.9,1]))
        print("norm quantiles", np.quantile(norm,[0,.1,.5,.9,1]))
        print("BN gamma",np.quantile(gam,[0,.1,.5,.9,1]), "beta", np.quantile(W["bn6_beta"],[0,.1,.5,.9,1]))
for name in ["fc1_w","fc2_w"]:
    a=np.asarray(W[name],dtype=np.float64)
    print(name, "norm",np.linalg.norm(a), "singular values",np.round(np.linalg.svd(a,compute_uv=False),5))
