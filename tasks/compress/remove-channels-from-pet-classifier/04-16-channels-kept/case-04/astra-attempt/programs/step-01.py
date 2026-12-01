# WHY: Inspect weight-only structure to identify a suitable compression mechanism.
import numpy as np
print("keys", list(W.keys()))
for l in range(1,7):
    w=np.asarray(W[f"conv{l}_w"],dtype=np.float64)
    b=np.asarray(W[f"conv{l}_b"],dtype=np.float64)
    gamma=np.asarray(W[f"bn{l}_gamma"],dtype=np.float64)
    beta=np.asarray(W[f"bn{l}_beta"],dtype=np.float64)
    mean=np.asarray(W[f"bn{l}_mean"],dtype=np.float64)
    var=np.asarray(W[f"bn{l}_var"],dtype=np.float64)
    scale=gamma/np.sqrt(var+1e-5)
    folded=w*scale.reshape(-1,1,1,1)
    bias=scale*(b-mean)+beta
    s=np.linalg.svd(folded.reshape(w.shape[0],-1),compute_uv=False)
    print(f"layer {l}: w range {w.min():.5g},{w.max():.5g}; scale range {scale.min():.5g},{scale.max():.5g}")
    print("  folded norms quantiles",np.quantile(np.linalg.norm(folded.reshape(w.shape[0],-1),axis=1),[0,.1,.5,.9,1]))
    print("  folded bias quantiles",np.quantile(bias,[0,.1,.5,.9,1]))
    print("  singular values",s[:24], "tail",s[-6:])
for name in ["fc1_w","fc1_b","fc2_w","fc2_b"]:
    a=np.asarray(W[name],dtype=np.float64)
    print(name, "norm",np.linalg.norm(a), "range",a.min(),a.max())
    if a.ndim==2:
        print("  singular values",np.linalg.svd(a,compute_uv=False))
