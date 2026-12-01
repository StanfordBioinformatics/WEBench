# WHY: Inspect weight structure and spectra to identify a weight-only compression design.
import numpy as np
from pathlib import Path
print(type(W), list(W.keys()))
for l in range(1,7):
    w=np.asarray(W[f"conv{l}_w"], dtype=np.float64)
    gamma=np.asarray(W[f"bn{l}_gamma"], dtype=np.float64)
    var=np.asarray(W[f"bn{l}_var"], dtype=np.float64)
    scale=gamma/np.sqrt(var+1e-5)
    b=scale*(W[f"conv{l}_b"]-W[f"bn{l}_mean"])+W[f"bn{l}_beta"]
    f=(w*scale[:,None,None,None]).reshape(len(scale),-1)
    s=np.linalg.svd(f,compute_uv=False)
    norms=np.linalg.norm(f,axis=1)
    print("layer",l,"folded norm quantiles",np.quantile(norms,[0,.1,.25,.5,.75,.9,1]))
    print("bias quantiles",np.quantile(b,[0,.1,.25,.5,.75,.9,1]))
    print("singular values",np.round(s[:40],5), "tail",s[-5:])
    if l==6:
        np.savez("/work/folded6.npz", w=f.reshape(w.shape),b=b)
        u=f/norms[:,None]
        corr=u@u.T
        np.fill_diagonal(corr,-2)
        print("nearest filter correlations",np.quantile(corr.max(1),[0,.1,.25,.5,.75,.9,1]))
for name in ["fc1_w","fc2_w"]:
    a=np.asarray(W[name],dtype=np.float64)
    print(name,"sv",np.linalg.svd(a,compute_uv=False))
    print("column norms",np.quantile(np.linalg.norm(a,axis=0),[0,.1,.25,.5,.75,.9,1]))
np.savez("/work/source_weights.npz",**{k:np.asarray(v) for k,v in W.items()})
