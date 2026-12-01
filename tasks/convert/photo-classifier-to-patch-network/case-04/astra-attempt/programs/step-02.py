# WHY: Measure weight-tensor structure, spatial concentration, and channel redundancy; no network is run.
import numpy as np
W=np.load("/work/source_weights.npz")
for i in range(1,7):
    w=W[f"conv{i}_w"]
    mat=w.reshape(len(w),-1)
    s=np.linalg.svd(mat,compute_uv=False)
    dc=w.sum(axis=(2,3))
    sd=np.linalg.svd(dc,compute_uv=False)
    print("\nCONV",i)
    print("spatial energy",np.round((w*w).sum(axis=(0,1)),3))
    print("DC energy / total",np.linalg.norm(dc)**2/np.linalg.norm(w)**2)
    print("SVD energy ranks 4,8,16,32:",[round(float((s[:r]**2).sum()/(s*s).sum()),3) for r in [4,8,16,32]])
    print("DC SVD energy ranks 4,8,16:",[round(float((sd[:r]**2).sum()/(sd*sd).sum()),3) for r in [4,8,16]])
    print("channel sum quantiles",np.round(np.quantile(dc.sum(1),[0,.25,.5,.75,1]),3))
w=W["conv1_w"]
for k in range(32):
    print("C1",k,"bias",round(W["conv1_b"][k],3),
          "RGB sum",np.round(w[k].sum((1,2)),3),
          "norm",round(np.linalg.norm(w[k]),3))
for k in ["fc1_w","fc2_w"]:
    a=W[k];s=np.linalg.svd(a,compute_uv=False)
    print(k,"singular values",np.round(s[:20],3))
    print(k,"row norm",np.round(np.linalg.norm(a,axis=1),3))
