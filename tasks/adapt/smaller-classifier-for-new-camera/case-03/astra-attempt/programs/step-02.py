# WHY: Measure filter redundancy and spatial structure to guide weight-only tensor compression.
import numpy as np
S=np.load("/work/source_weights.npz")
for i in range(1,7):
    w=S[f"conv{i}_w"]; b=S[f"conv{i}_b"]
    f=w.reshape(len(b),-1)
    norm=np.linalg.norm(f,axis=1)
    corr=(f@f.T)/(norm[:,None]*norm[None,:])
    np.fill_diagonal(corr,-1)
    s=np.linalg.svd(f,compute_uv=False)
    print("\nCONV",i)
    print("row norm quantiles:",np.round(np.quantile(norm,[0,.25,.5,.75,1]),3))
    print("bias/norm quantiles:",np.round(np.quantile(b/norm,[0,.25,.5,.75,1]),3))
    print("max cosine quantiles:",np.round(np.quantile(corr.max(1),[0,.25,.5,.75,1]),3))
    print("SVD energy at ranks",[(r,round(float((s[:r]**2).sum()/(s**2).sum()),3)) for r in [8,16,32,64] if r<=len(s)])
    print("spatial rms:",np.round(np.sqrt(np.mean(w*w,axis=(0,1))),3))
    dc=w.sum((2,3))
    print("DC energy / total",round(float(np.sum(dc*dc)/np.sum(w*w)),3))
for k in ["attn_q","fc1_b","fc2_b"]:
    print(k, np.round(S[k],3))
for k in ["fc1_w","fc2_w"]:
    a=S[k]; s=np.linalg.svd(a,compute_uv=False)
    print(k, "singular values",np.round(s[:32],3))
print("conv1 bias", np.round(S["conv1_b"],3))
print("conv1 channel sums:\n",np.round(S["conv1_w"].sum((2,3)),3))
